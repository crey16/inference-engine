// Tests for the thread pool and multithreaded linear().
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "ops.h"
#include "thread_pool.h"

namespace engine {
namespace {

TEST(ThreadPool, CoversEveryIndexExactlyOnce) {
    for (size_t threads : {1u, 2u, 3u, 8u}) {
        ThreadPool pool(threads);
        for (size_t n : {0u, 1u, 2u, 7u, 1000u}) {
            std::vector<std::atomic<int>> hits(n);
            pool.parallel_for(n, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) ++hits[i];
            });
            for (size_t i = 0; i < n; ++i)
                ASSERT_EQ(hits[i].load(), 1) << threads << " threads, n " << n << ", i " << i;
        }
    }
}

TEST(ThreadPool, ReusableManyTimes) {
    // Decode calls parallel_for hundreds of times per token; make sure
    // back-to-back jobs never mix up or lose work.
    ThreadPool pool(4);
    std::atomic<long> total{0};
    for (int job = 0; job < 2000; ++job)
        pool.parallel_for(100, [&](size_t b, size_t e) { total += static_cast<long>(e - b); });
    EXPECT_EQ(total.load(), 2000L * 100);
}

// Workers spin for ~200 us, then sleep. Pause longer than that between jobs
// so the wake-from-sleep path runs, not just the spinning one.
TEST(ThreadPool, WakesSleepingWorkers) {
    ThreadPool pool(4);
    for (int round = 0; round < 5; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        std::vector<std::atomic<int>> hits(40);
        pool.parallel_for(40, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) ++hits[i];
        });
        for (auto& h : hits) ASSERT_EQ(h.load(), 1) << "round " << round;
    }
}

TEST(ThreadPool, ExceptionReachesCaller) {
    ThreadPool pool(4);
    EXPECT_THROW(pool.parallel_for(100, [](size_t b, size_t) {
        if (b > 0) throw std::runtime_error("worker failed");
    }), std::runtime_error);
    // And the pool still works afterwards.
    std::atomic<int> count{0};
    pool.parallel_for(10, [&](size_t b, size_t e) { count += static_cast<int>(e - b); });
    EXPECT_EQ(count.load(), 10);
}

// REVIEW(determinism): Threads change who computes each output, not how.
// So results must be bit-identical, which is why this uses EXPECT_EQ on
// floats (deliberately, unlike everywhere else).
TEST(ParallelLinear, IdenticalToSingleThreaded) {
    const size_t rows = 5, in = 96, out = 131;  // odd sizes: chunks of unequal length
    Matrix x(rows, in);
    std::vector<float> W(out * in);
    for (size_t i = 0; i < x.data.size(); ++i) x.data[i] = std::sin(0.37f * i);
    for (size_t i = 0; i < W.size(); ++i) W[i] = std::cos(0.11f * i);

    set_num_threads(1);
    const Matrix expected = linear(x, W.data(), out);
    for (size_t threads : {2u, 3u, 8u}) {
        set_num_threads(threads);
        EXPECT_EQ(num_threads(), threads);
        const Matrix got = linear(x, W.data(), out);
        EXPECT_EQ(got.data, expected.data) << threads << " threads";
    }
    set_num_threads(1);
}

}  // namespace
}  // namespace engine
