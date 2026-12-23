#include "scheduler.h"

#include <exception>
#include <stdexcept>
#include <utility>

namespace engine {

Scheduler::Scheduler(const Engine& engine, size_t max_batch)
    : engine_(engine), max_batch_(max_batch == 0 ? 1 : max_batch), worker_([this] { loop(); }) {}

Scheduler::~Scheduler() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    worker_.join();
}

std::future<GenerateResult> Scheduler::submit(GenerateRequest request) {
    Job job;
    job.seq = std::make_unique<Sequence>(engine_, std::move(request));  // may throw: bad request
    std::future<GenerateResult> result = job.promise.get_future();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) throw std::runtime_error("the scheduler is stopping");
        queue_.push_back(std::move(job));
    }
    wake_.notify_one();
    return result;
}

size_t Scheduler::load() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size() + running_;
}

void Scheduler::loop() {
    std::vector<Job> running;  // only this thread touches it
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stopping_ || !queue_.empty() || !running.empty(); });
            if (stopping_) break;
            // Admit waiting requests while there is room.
            while (!queue_.empty() && running.size() < max_batch_) {
                running.push_back(std::move(queue_.front()));
                queue_.pop_front();
                running.back().seq->start_time_now();
            }
            running_ = running.size();
        }

        std::vector<Sequence*> active;
        for (Job& job : running) active.push_back(job.seq.get());
        try {
            engine_.step(active);
        } catch (...) {
            // A failed step (e.g. a callback threw) fails every running request.
            for (Job& job : running) job.promise.set_exception(std::current_exception());
            running.clear();
            const std::lock_guard<std::mutex> lock(mutex_);
            running_ = 0;
            continue;
        }

        // Hand back the finished ones; keep the rest for the next step.
        std::vector<Job> still;
        for (Job& job : running) {
            if (!job.seq->done()) {
                still.push_back(std::move(job));
                continue;
            }
            try {
                job.promise.set_value(job.seq->take_result());
            } catch (...) {
                job.promise.set_exception(std::current_exception());
            }
        }
        running = std::move(still);
        const std::lock_guard<std::mutex> lock(mutex_);
        running_ = running.size();
    }

    // Stopping: fail whatever is left.
    const auto stopped = std::make_exception_ptr(std::runtime_error("the scheduler stopped"));
    for (Job& job : running) job.promise.set_exception(stopped);
    const std::lock_guard<std::mutex> lock(mutex_);
    for (Job& job : queue_) job.promise.set_exception(stopped);
    queue_.clear();
    running_ = 0;
}

}  // namespace engine
