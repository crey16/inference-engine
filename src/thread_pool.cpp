#include "thread_pool.h"

#include <chrono>

namespace engine {

namespace {

// Tells the CPU we are busy-waiting, so it can save power and let the other
// hardware thread on the core run. Costs a few nanoseconds.
inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__x86_64__)
    asm volatile("pause");
#endif
}

constexpr auto kSpinTime = std::chrono::microseconds(200);
constexpr size_t kChunksPerThread = 4;

uint32_t generation_of(uint64_t s) { return static_cast<uint32_t>(s >> 32); }
uint32_t chunks_of(uint64_t s) { return static_cast<uint32_t>((s >> 16) & 0xFFFF); }
uint32_t next_of(uint64_t s) { return static_cast<uint32_t>(s & 0xFFFF); }
uint64_t pack(uint32_t gen, uint32_t chunks, uint32_t next) {
    return (static_cast<uint64_t>(gen) << 32) | (static_cast<uint64_t>(chunks) << 16) | next;
}

}  // namespace

ThreadPool::ThreadPool(size_t n_threads) {
    for (size_t i = 1; i < n_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::work_on(uint32_t generation) {
    uint64_t s = state_.load(std::memory_order_acquire);
    for (;;) {
        if (generation_of(s) != generation || next_of(s) >= chunks_of(s)) return;
        // Claim chunk next_of(s). On failure s is reloaded and we try again.
        if (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            continue;
        const size_t chunk = next_of(s), chunks = chunks_of(s);
        const size_t begin = job_n_ * chunk / chunks;
        const size_t end = job_n_ * (chunk + 1) / chunks;
        try {
            if (begin < end) (*job_)(begin, end);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
        completed_.fetch_add(1, std::memory_order_release);
        s = state_.load(std::memory_order_acquire);
    }
}

bool ThreadPool::wait_for_job(uint32_t seen) {
    // 1. Spin. Check the clock only every 256 iterations; reading it is slower
    //    than checking the counter.
    const auto deadline = std::chrono::steady_clock::now() + kSpinTime;
    for (unsigned i = 1;; ++i) {
        if (generation_of(state_.load(std::memory_order_acquire)) != seen) return true;
        if (stop_.load(std::memory_order_relaxed)) return false;
        cpu_relax();
        if (i % 256 == 0 && std::chrono::steady_clock::now() > deadline) break;
    }
    // 2. Sleep.
    // REVIEW(lost-wakeup): The danger is a worker deciding to sleep just as a
    // job is posted, and never being woken. It cannot happen here: the worker
    // registers in sleepers_ and re-checks the job number under the mutex, and
    // parallel_for publishes the new job in state_ BEFORE reading sleepers_. Both use
    // sequentially consistent atomics, so at least one side sees the other:
    // either the worker sees the new job and does not sleep, or parallel_for
    // sees a sleeper and wakes it (taking the same mutex, so the notify cannot
    // slip in between the worker's check and its wait).
    std::unique_lock<std::mutex> lock(mutex_);
    sleepers_.fetch_add(1);
    start_cv_.wait(lock, [&] { return stop_.load() || generation_of(state_.load()) != seen; });
    sleepers_.fetch_sub(1);
    return !stop_.load();
}

void ThreadPool::worker_loop() {
    uint32_t seen = 0;
    while (wait_for_job(seen)) {
        seen = generation_of(state_.load(std::memory_order_acquire));
        work_on(seen);
    }
}

void ThreadPool::parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn) {
    if (workers_.empty() || n < 2) {
        if (n > 0) fn(0, n);
        return;
    }
    const size_t want = size() * kChunksPerThread;
    const uint32_t chunks = static_cast<uint32_t>(n < want ? n : want);
    const uint32_t generation = generation_of(state_.load(std::memory_order_relaxed)) + 1;

    job_ = &fn;
    job_n_ = n;
    error_ = nullptr;
    completed_.store(0, std::memory_order_relaxed);
    // REVIEW(memory-order): This store "publishes" job_, job_n_ and the reset
    // of completed_: a worker that reads the new state_ with an acquire load
    // (or a successful compare-and-swap) is guaranteed to also see those
    // writes. Sequentially consistent, so it is also ordered before the
    // sleepers_ read below (see lost-wakeup).
    state_.store(pack(generation, chunks, 0));
    if (sleepers_.load() > 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        start_cv_.notify_all();
    }

    work_on(generation);  // the calling thread claims chunks too

    // Every chunk is claimed; wait for the ones other threads are still running.
    while (completed_.load(std::memory_order_acquire) != chunks) cpu_relax();
    std::exception_ptr error;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error = error_;
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace engine
