// Continuous batching: requests arrive at any time from any thread, and one
// worker thread runs them together, one forward pass per step for all running
// requests. Used by the HTTP server (src/server.*).
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "engine.h"

namespace engine {

// REVIEW(continuous-batching): Static batching waits for a whole batch to
// finish before starting new work, so one long reply holds everyone up.
// Here the batch is re-formed at EVERY step: finished requests leave at once
// and waiting ones join (their prompt is processed in the same forward pass
// as the others' next tokens). Each request's result is still identical to
// running it alone; only the waiting changes.
class Scheduler {
public:
    // At most `max_batch` requests run together; others wait in order.
    explicit Scheduler(const Engine& engine, size_t max_batch = 8);
    // Stops the worker. Requests not finished by then fail with an exception
    // from their future.
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Checks the request (throws std::runtime_error at once if invalid), then
    // queues it. on_text, if set, is called on the worker thread.
    std::future<GenerateResult> submit(GenerateRequest request);

    // Requests waiting or running right now (for monitoring).
    size_t load() const;

private:
    struct Job {
        std::unique_ptr<Sequence> seq;
        std::promise<GenerateResult> promise;
    };
    void loop();

    const Engine& engine_;
    const size_t max_batch_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Job> queue_;    // waiting, guarded by mutex_
    size_t running_ = 0;       // guarded by mutex_
    bool stopping_ = false;    // guarded by mutex_
    std::thread worker_;       // last: starts after everything above exists
};

}  // namespace engine
