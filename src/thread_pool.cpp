#include "thread_pool.h"

namespace engine {

ThreadPool::ThreadPool(size_t n_threads) {
    for (size_t i = 1; i < n_threads; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::run_chunk(size_t index) {
    const size_t begin = job_n_ * index / size();
    const size_t end = job_n_ * (index + 1) / size();
    if (begin == end) return;
    try {
        (*job_)(begin, end);
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) error_ = std::current_exception();
    }
}

void ThreadPool::worker_loop(size_t index) {
    size_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
        }
        run_chunk(index);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--pending_ == 0) done_cv_.notify_one();
        }
    }
}

void ThreadPool::parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn) {
    if (workers_.empty() || n < 2) {
        if (n > 0) fn(0, n);
        return;
    }
    // REVIEW(synchronization): Everything the workers read (job_, job_n_) is
    // written while holding the mutex, and they read it only after taking the
    // same mutex. That lock/unlock pair is what guarantees they see the new
    // values; without it the compiler or CPU may reorder the writes.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = &fn;
        job_n_ = n;
        pending_ = workers_.size();
        error_ = nullptr;
        ++generation_;
    }
    start_cv_.notify_all();
    run_chunk(0);  // the calling thread takes chunk 0
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&] { return pending_ == 0; });
        job_ = nullptr;
        error = error_;
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace engine
