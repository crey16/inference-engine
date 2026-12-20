// A fixed set of worker threads that split loops between them.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace engine {

// REVIEW(thread-pool): Starting a thread costs tens of microseconds. A decode
// step calls linear() about 210 times, so creating threads per call would eat
// much of the gain. Instead the threads are created once and sleep on a
// condition variable until parallel_for hands them work. The calling thread
// does a share of the work too, then waits until every worker has finished.
class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads);  // n_threads includes the calling thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const { return workers_.size() + 1; }

    // Splits [0, n) into size() contiguous chunks and calls fn(begin, end) on
    // each, in parallel. Returns when all are done. If any call throws, the
    // first exception is rethrown here.
    void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn);

private:
    void worker_loop(size_t index);
    void run_chunk(size_t index);

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_;  // workers wait here for a job
    std::condition_variable done_cv_;   // the caller waits here for the workers
    const std::function<void(size_t, size_t)>* job_ = nullptr;
    size_t job_n_ = 0;
    size_t generation_ = 0;  // incremented per job so workers can tell a new job from an old one
    size_t pending_ = 0;     // workers still running the current job
    bool stop_ = false;
    std::exception_ptr error_;
};

}  // namespace engine
