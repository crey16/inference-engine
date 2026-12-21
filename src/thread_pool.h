// A fixed set of worker threads that split loops between them.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace engine {

// REVIEW(thread-pool): Starting a thread costs tens of microseconds. A decode
// step calls linear() about 210 times, so creating threads per call would eat
// much of the gain. Instead the threads are created once and reused.
//
// REVIEW(spin-wait): Between jobs, a worker first SPINS: it keeps checking an
// atomic counter for a new job, for up to about 200 microseconds, and only
// then sleeps on a condition variable. Waking a sleeping thread costs several
// microseconds, paid ~210 times per token; during generation the next job
// arrives within microseconds, so spinning workers pick it up almost at once.
// When generation stops, workers fall asleep after the short spin, so an idle
// engine does not burn CPU. llama.cpp's pool works the same way.
//
// REVIEW(work-claiming): Each job is cut into about 4 chunks per thread, and
// threads repeatedly CLAIM the next unclaimed chunk until none are left. With
// fixed one-chunk-per-thread splits, a thread the OS pauses (or a slow
// efficiency core) makes everyone wait; with claiming, the others simply take
// its share. Chunk boundaries do not depend on which thread runs them, so
// results stay bit-identical.
class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads);  // n_threads includes the calling thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const { return workers_.size() + 1; }

    // Splits [0, n) into size() contiguous chunks and calls fn(begin, end) on
    // each, in parallel. Returns when all are done. If any call throws, the
    // first exception is rethrown here. Not safe to call from two threads at once.
    void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn);

private:
    void worker_loop();
    void work_on(uint32_t generation);    // claim and run chunks of that job until none are left
    bool wait_for_job(uint32_t seen);     // false when the pool is stopping

    std::vector<std::thread> workers_;

    // The current job. Written by parallel_for before it publishes state_,
    // read by a worker only after it has claimed one of the job's chunks.
    const std::function<void(size_t, size_t)>* job_ = nullptr;
    size_t job_n_ = 0;

    // REVIEW(packed-state): One 64-bit atomic holds the job number (32 bits),
    // its chunk count (16 bits) and the next unclaimed chunk (16 bits). A
    // worker claims a chunk with compare-and-swap on the WHOLE word, so the
    // claim fails if a new job has replaced the one it saw. Keeping these in
    // separate variables would let a late worker pair one job's chunk number
    // with the next job's function.
    std::atomic<uint64_t> state_{0};
    std::atomic<size_t> completed_{0};  // chunks of the current job finished
    std::atomic<size_t> sleepers_{0};   // workers asleep on start_cv_
    std::atomic<bool> stop_{false};

    std::mutex mutex_;                  // guards sleeping/waking and error_
    std::condition_variable start_cv_;  // sleeping workers wait here
    std::exception_ptr error_;
};

}  // namespace engine
