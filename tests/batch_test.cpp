// Tests for batching: several sequences in one forward pass, batched
// generation, and the continuous-batching scheduler. The rule throughout:
// batching changes speed, never results.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <future>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.h"
#include "scheduler.h"
#include "model.h"
#include "ops.h"
#include "test_paths.h"
#include "weights.h"

using namespace engine;

namespace {

std::vector<int32_t> tokens(size_t n, int32_t seed) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < n; ++i) ids.push_back(static_cast<int32_t>((seed * 31 + i * 17) % 300 + 3));
    return ids;
}

const Engine& tiny_engine() {
    static const Engine eng(test::kTinyModel, test::kTokenizer, test::backend());
    return eng;
}

// A mix of requests that finish at different times for different reasons.
std::vector<GenerateRequest> mixed_requests() {
    std::vector<GenerateRequest> reqs;
    GenerateRequest greedy;
    greedy.prompt_ids = tokens(9, 3);
    greedy.max_tokens = 30;
    greedy.stop_at_eos = false;
    reqs.push_back(greedy);

    for (uint64_t seed : {1u, 2u, 3u}) {
        GenerateRequest sampled;
        sampled.prompt_ids = tokens(4 + seed, static_cast<int32_t>(seed));
        sampled.max_tokens = 10 * seed;
        sampled.sampling.temperature = 0.9f;
        sampled.sampling.top_p = 0.9f;
        sampled.sampling.seed = seed;
        sampled.stop_at_eos = false;
        reqs.push_back(sampled);
    }

    GenerateRequest stops = reqs[1];
    stops.stop = {"e", "a"};  // common bytes: ends early with StopString
    stops.max_tokens = 50;
    reqs.push_back(stops);

    GenerateRequest choice;
    choice.prompt_ids = tokens(6, 8);
    choice.choice_ids = {{10, 11, 12}, {10, 40}, {200}};
    reqs.push_back(choice);

    GenerateRequest one;
    one.prompt_ids = {7};
    one.max_tokens = 1;
    reqs.push_back(one);
    return reqs;
}

void expect_same(const GenerateResult& a, const GenerateResult& b, const std::string& what) {
    EXPECT_EQ(a.text, b.text) << what;
    EXPECT_EQ(a.ids, b.ids) << what;
    EXPECT_EQ(a.prompt_ids, b.prompt_ids) << what;
    EXPECT_EQ(a.finish, b.finish) << what;
    EXPECT_EQ(a.choice, b.choice) << what;
}

}  // namespace

// Three sequences in different states, in one pass: a fresh 5-token prompt, a
// sequence with 7 tokens already cached getting one decode token, and a fresh
// single token. Each logits row must equal running that sequence alone, bit
// for bit, for every weight format and thread count.
TEST(ForwardBatch, EqualsEachSequenceAlone) {
    for (const char* fixture : {"tests/fixtures/tiny", "tests/fixtures/tiny-f16", "tests/fixtures/tiny-q8",
                                "tests/fixtures/tiny-q4"}) {
        WeightFile weights(test::source_path(std::string(fixture) + "/model.bin"));
        const Model model(weights);
        for (size_t threads : {1u, 4u}) {
            set_num_threads(threads);
            const std::vector<int32_t> a = tokens(5, 1), b_prefix = tokens(7, 2), b_new = {42},
                                       c = {9};
            KVCache ca(model.config(), 16), cb(model.config(), 16), cc(model.config(), 16);
            model.forward(b_prefix, cb);
            KVCache ca_solo = ca, cb_solo = cb, cc_solo = cc;  // copies for the solo runs

            const Matrix batch = model.forward_batch({{a.data(), a.size(), &ca},
                                                      {b_new.data(), 1, &cb},
                                                      {c.data(), 1, &cc}});
            ASSERT_EQ(batch.rows, 3u);
            const Matrix sa = model.forward(a, ca_solo, true);
            const Matrix sb = model.forward(b_new, cb_solo, true);
            const Matrix sc = model.forward(c, cc_solo, true);
            for (size_t v = 0; v < batch.cols; ++v) {
                ASSERT_EQ(batch.row(0)[v], sa.row(0)[v]) << fixture << " threads " << threads;
                ASSERT_EQ(batch.row(1)[v], sb.row(0)[v]) << fixture << " threads " << threads;
                ASSERT_EQ(batch.row(2)[v], sc.row(0)[v]) << fixture << " threads " << threads;
            }
            EXPECT_EQ(ca.size(), 5u);
            EXPECT_EQ(cb.size(), 8u);
            EXPECT_EQ(cc.size(), 1u);

            // The caches the batch filled continue exactly like the solo ones.
            const std::vector<int32_t> next = {77};
            const Matrix after_batch = model.forward(next, cb, true);
            const Matrix after_solo = model.forward(next, cb_solo, true);
            for (size_t v = 0; v < after_batch.cols; ++v)
                ASSERT_EQ(after_batch.row(0)[v], after_solo.row(0)[v]) << fixture;
        }
    }
    set_num_threads(1);
}

TEST(ForwardBatch, RejectsBadBatches) {
    WeightFile weights(test::kTinyModel);
    const Model model(weights);
    KVCache cache(model.config(), 4), other(model.config(), 4);
    const std::vector<int32_t> ids = {1, 2};
    EXPECT_THROW(model.forward_batch({}), std::runtime_error);
    EXPECT_THROW(model.forward_batch({{ids.data(), 2, &cache}, {ids.data(), 2, &cache}}),
                 std::runtime_error);  // shared cache
    EXPECT_THROW(model.forward_batch({{ids.data(), 0, &cache}}), std::runtime_error);
    const std::vector<int32_t> five = {1, 2, 3, 4, 5};
    EXPECT_THROW(model.forward_batch({{ids.data(), 2, &cache}, {five.data(), 5, &other}}),
                 std::runtime_error);  // does not fit
    EXPECT_EQ(cache.size(), 0u);  // nothing was stored by the failed calls
}

// generate_batch gives each request exactly what generate() gives it alone,
// although the requests finish at different steps for different reasons.
TEST(GenerateBatch, EqualsEachRequestAlone) {
    const Engine& eng = tiny_engine();
    const std::vector<GenerateRequest> reqs = mixed_requests();
    for (size_t threads : {1u, 4u}) {
        set_num_threads(threads);
        const std::vector<GenerateResult> batch = eng.generate_batch(reqs);
        ASSERT_EQ(batch.size(), reqs.size());
        std::vector<FinishReason> reasons;
        for (size_t i = 0; i < reqs.size(); ++i) {
            expect_same(batch[i], eng.generate(reqs[i]), "request " + std::to_string(i));
            reasons.push_back(batch[i].finish);
        }
        // The mix really does cover different endings.
        EXPECT_NE(std::find(reasons.begin(), reasons.end(), FinishReason::StopString), reasons.end());
        EXPECT_NE(std::find(reasons.begin(), reasons.end(), FinishReason::Choice), reasons.end());
        EXPECT_NE(std::find(reasons.begin(), reasons.end(), FinishReason::Length), reasons.end());
    }
    set_num_threads(1);
}

// Streaming in a batch: each request's pieces concatenate to its own text,
// and a request that cancels stops alone without disturbing the others.
TEST(GenerateBatch, StreamsAndCancelsPerRequest) {
    const Engine& eng = tiny_engine();
    std::vector<GenerateRequest> reqs = mixed_requests();
    std::vector<std::string> streamed(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i)
        reqs[i].on_text = [&streamed, i](const std::string& piece) {
            streamed[i] += piece;
            return true;
        };
    size_t calls = 0;
    reqs[0].on_text = [&](const std::string& piece) {  // cancels on its 3rd piece
        streamed[0] += piece;
        return ++calls < 3;
    };
    const std::vector<GenerateResult> batch = eng.generate_batch(reqs);
    EXPECT_EQ(batch[0].finish, FinishReason::Cancelled);
    EXPECT_EQ(calls, 3u);
    for (size_t i = 1; i < reqs.size(); ++i) {
        EXPECT_EQ(streamed[i], batch[i].text) << i;
        GenerateRequest alone = reqs[i];
        alone.on_text = nullptr;
        expect_same(batch[i], eng.generate(alone), "request " + std::to_string(i));
    }
}

TEST(GenerateBatch, InvalidRequestThrowsBeforeAnyWork) {
    const Engine& eng = tiny_engine();
    std::vector<GenerateRequest> reqs = mixed_requests();
    reqs[2].prompt_ids.clear();
    reqs[2].prompt = "";
    EXPECT_THROW(eng.generate_batch(reqs), std::runtime_error);
}

// Requests submitted from many threads at once, more than fit in one batch:
// every result equals running that request alone.
TEST(SchedulerTest, ConcurrentSubmissionsGiveSoloResults) {
    const Engine& eng = tiny_engine();
    set_num_threads(4);
    const std::vector<GenerateRequest> reqs = mixed_requests();
    std::vector<GenerateResult> solo;
    for (const GenerateRequest& r : reqs) solo.push_back(eng.generate(r));
    {
        Scheduler scheduler(eng, /*max_batch=*/3);
        std::vector<std::future<GenerateResult>> futures(reqs.size() * 3);
        std::vector<std::thread> clients;
        for (size_t c = 0; c < 3; ++c)
            clients.emplace_back([&, c] {
                for (size_t i = 0; i < reqs.size(); ++i)
                    futures[c * reqs.size() + i] = scheduler.submit(reqs[i]);
            });
        for (std::thread& t : clients) t.join();
        for (size_t k = 0; k < futures.size(); ++k)
            expect_same(futures[k].get(), solo[k % reqs.size()], "request " + std::to_string(k));
        // Once everything is handed back, nothing is counted as waiting or running.
        for (int i = 0; i < 100 && scheduler.load() != 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        EXPECT_EQ(scheduler.load(), 0u);
    }
    set_num_threads(1);
}

// A request that arrives while another is half way through joins the running
// batch; neither result changes.
TEST(SchedulerTest, LateArrivalJoinsRunningBatch) {
    const Engine& eng = tiny_engine();
    GenerateRequest long_req = mixed_requests()[0];
    long_req.max_tokens = 60;
    GenerateRequest late = mixed_requests()[2];
    const GenerateResult long_solo = eng.generate(long_req);
    const GenerateResult late_solo = eng.generate(late);

    Scheduler scheduler(eng, 4);
    std::promise<void> halfway;
    size_t pieces = 0;
    long_req.on_text = [&](const std::string&) {
        if (++pieces == 10) halfway.set_value();
        return true;
    };
    std::future<GenerateResult> first = scheduler.submit(long_req);
    halfway.get_future().wait();
    std::future<GenerateResult> second = scheduler.submit(late);
    const GenerateResult late_batched = second.get();
    const GenerateResult long_batched = first.get();
    expect_same(long_batched, long_solo, "long request");
    expect_same(late_batched, late_solo, "late request");
}

TEST(SchedulerTest, BadRequestThrowsAtSubmit) {
    Scheduler scheduler(tiny_engine());
    GenerateRequest bad;
    bad.prompt_ids = {1};
    bad.stop = {""};
    EXPECT_THROW(scheduler.submit(bad), std::runtime_error);
}

// Destroying the scheduler with work left does not hang: the futures fail.
TEST(SchedulerTest, StoppingFailsUnfinishedRequests) {
    const Engine& eng = tiny_engine();
    std::vector<std::future<GenerateResult>> futures;
    {
        Scheduler scheduler(eng, 1);
        for (int i = 0; i < 5; ++i) {
            GenerateRequest r = mixed_requests()[0];
            r.max_tokens = 100;  // the tiny model supports 128 positions
            futures.push_back(scheduler.submit(r));
        }
    }
    size_t failed = 0;
    for (auto& f : futures) {
        try {
            f.get();
        } catch (const std::runtime_error&) {
            ++failed;
        }
    }
    EXPECT_GE(failed, 4u);  // at most the first could have finished
}

// ---- Prefix cache ----

namespace {
std::vector<GenerateRequest> shared_prefix_requests() {
    const std::vector<int32_t> base = tokens(12, 5);
    std::vector<GenerateRequest> reqs;
    auto add = [&](std::vector<int32_t> ids, float temperature, uint64_t seed) {
        GenerateRequest r;
        r.prompt_ids = std::move(ids);
        r.max_tokens = 12;
        r.stop_at_eos = false;
        r.sampling.temperature = temperature;
        r.sampling.seed = seed;
        reqs.push_back(r);
    };
    add(base, 0.0f, 0);                    // stored
    std::vector<int32_t> longer = base;    // starts with all of base
    longer.insert(longer.end(), {50, 60, 70});
    add(longer, 0.9f, 4);
    add(base, 0.8f, 9);                    // identical prompt
    std::vector<int32_t> fork(base.begin(), base.begin() + 6);  // shares 6 tokens
    fork.insert(fork.end(), {90, 91});
    add(fork, 0.0f, 0);
    add({299, 298, 297}, 0.0f, 0);         // shares nothing
    return reqs;
}
}  // namespace

// Reusing cached prefixes changes nothing but the time.
TEST(PrefixCacheTest, ResultsIdenticalToNoCache) {
    Engine cached(test::kTinyModel, test::kTokenizer, test::backend());
    cached.enable_prefix_cache(64u << 20);
    const std::vector<GenerateRequest> reqs = shared_prefix_requests();
    const std::vector<size_t> expected_reuse = {0, 12, 11, 6, 0};
    for (size_t i = 0; i < reqs.size(); ++i) {
        const GenerateResult with = cached.generate(reqs[i]);
        expect_same(with, tiny_engine().generate(reqs[i]), "request " + std::to_string(i));
        EXPECT_EQ(with.cached_prompt_tokens, expected_reuse[i]) << i;
    }
    // Batches and the scheduler use it too, with the same results.
    const std::vector<GenerateResult> batch = cached.generate_batch(reqs);
    Scheduler scheduler(cached, 2);
    std::vector<std::future<GenerateResult>> futures;
    for (const GenerateRequest& r : reqs) futures.push_back(scheduler.submit(r));
    for (size_t i = 0; i < reqs.size(); ++i) {
        const GenerateResult solo_result = tiny_engine().generate(reqs[i]);
        expect_same(batch[i], solo_result, "batched " + std::to_string(i));
        expect_same(futures[i].get(), solo_result, "scheduled " + std::to_string(i));
    }
}

TEST(PrefixCacheTest, StaysWithinItsMemoryLimit) {
    Engine cached(test::kTinyModel, test::kTokenizer, test::backend());
    // Room for about 40 positions of the tiny model.
    const size_t per_token = KVCache(cached.model().config(), 1).bytes();
    cached.enable_prefix_cache(40 * per_token);
    for (int32_t p = 0; p < 6; ++p) {
        GenerateRequest r;
        r.prompt_ids = tokens(15, 100 + p);  // unrelated prompts of 15 tokens
        r.max_tokens = 2;
        cached.generate(r);
        EXPECT_LE(cached.prefix_cache()->bytes(), 40 * per_token);
    }
    EXPECT_EQ(cached.prefix_cache()->entries(), 2u);  // 2 x 15 fit, 3 x 15 do not
    // A prompt that starts with a stored one replaces it instead of adding.
    GenerateRequest longer;
    longer.prompt_ids = tokens(15, 105);
    longer.prompt_ids.push_back(7);
    longer.max_tokens = 2;
    EXPECT_EQ(cached.generate(longer).cached_prompt_tokens, 15u);
    EXPECT_EQ(cached.prefix_cache()->entries(), 2u);
}
