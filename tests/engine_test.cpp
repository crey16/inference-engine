// Tests for the library API (src/engine.h).
//
// They use the tiny random model (320 token ids) with the real SmolLM2
// tokenizer. The tiny model's ids are the tokenizer's first 320 tokens: special
// tokens, single bytes and short pieces, so its output is gibberish but real
// bytes, which is enough to test text assembly, streaming and stop strings.
#include <gtest/gtest.h>

#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "ops.h"
#include "test_paths.h"
#include "unicode.h"

using namespace engine;

namespace {

const Engine& tiny_engine() {
    static const Engine eng(test::kTinyModel, test::kTokenizer, test::backend());
    return eng;
}

GenerateRequest sampled_request(uint64_t seed, size_t max_tokens = 40) {
    GenerateRequest req;
    req.prompt_ids = {5, 77, 140, 9, 300};
    req.max_tokens = max_tokens;
    req.sampling.temperature = 1.0f;
    req.sampling.seed = seed;
    req.stop_at_eos = false;
    return req;
}

std::string bytes_of(const Engine& eng, const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) s += eng.tokenizer().token_bytes(id);
    return s;
}

}  // namespace

// The API's greedy output equals PyTorch's greedy tokens stored in the
// reference file (prompt followed by generated ids).
TEST(EngineApi, GreedyMatchesPyTorchReference) {
    const Engine& eng = tiny_engine();
    WeightFile reference(test::kTinyReference);
    size_t checked = 0;
    for (size_t i = 0; reference.contains("prompt" + std::to_string(i) + "/input_ids"); ++i) {
        const std::string p = "prompt" + std::to_string(i) + "/";
        const TensorView& in = reference.get(p + "input_ids");
        const TensorView& greedy = reference.get(p + "greedy_ids");
        GenerateRequest req;
        req.prompt_ids.assign(in.i32(), in.i32() + in.num_elements());
        req.max_tokens = greedy.num_elements() - in.num_elements();
        req.stop_at_eos = false;  // PyTorch's reference run does not stop at end-of-text
        const GenerateResult r = eng.generate(req);
        ASSERT_EQ(r.ids.size(), req.max_tokens);
        for (size_t j = 0; j < r.ids.size(); ++j)
            EXPECT_EQ(r.ids[j], greedy.i32()[in.num_elements() + j]) << "prompt " << i << " token " << j;
        EXPECT_EQ(r.finish, FinishReason::Length);
        ++checked;
    }
    EXPECT_GE(checked, 3u);
}

// The API is a wrapper: with the same settings it picks the same tokens as
// Model::generate, including random sampling.
TEST(EngineApi, SameTokensAsModelGenerate) {
    const Engine& eng = tiny_engine();
    for (uint64_t seed : {1u, 2u, 3u}) {
        const GenerateRequest req = sampled_request(seed);
        Sampler sampler(req.sampling);
        std::vector<int32_t> expected =
            eng.model().generate(req.prompt_ids, req.max_tokens, sampler);
        expected.erase(expected.begin(), expected.begin() + req.prompt_ids.size());
        EXPECT_EQ(eng.generate(req).ids, expected) << "seed " << seed;
    }
}

// Text is exactly the generated tokens' bytes; the streamed pieces add up to
// it, and no piece boundary falls inside a multi-byte UTF-8 character.
TEST(EngineApi, StreamedPiecesAddUpToText) {
    const Engine& eng = tiny_engine();
    for (uint64_t seed = 0; seed < 20; ++seed) {
        GenerateRequest req = sampled_request(seed, 60);
        std::string streamed;
        req.on_text = [&](const std::string& piece) {
            EXPECT_FALSE(piece.empty());
            streamed += piece;
            return true;
        };
        const GenerateResult r = eng.generate(req);
        EXPECT_EQ(r.text, bytes_of(eng, r.ids));
        EXPECT_EQ(streamed, r.text) << "seed " << seed;
        EXPECT_EQ(r.prompt_ids, req.prompt_ids);
    }
}

// True if position b of s falls inside a complete, valid multi-byte UTF-8
// character (a lead byte before b and all its continuation bytes present).
// Broken sequences in random output do not count: they never become a character.
bool splits_valid_character(const std::string& s, size_t b) {
    auto cont = [&](size_t i) { return (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80; };
    for (size_t back = 1; back <= 3 && back <= b; ++back) {
        const unsigned char lead = static_cast<unsigned char>(s[b - back]);
        if ((lead & 0xC0) == 0x80) continue;  // still a continuation byte: look further back
        const size_t len = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        const size_t start = b - back;
        if (start + len <= b || start + len > s.size()) return false;
        for (size_t k = start + 1; k < start + len; ++k)
            if (!cont(k)) return false;
        return true;
    }
    return false;
}

TEST(EngineApi, PiecesNeverSplitACharacter) {
    const Engine& eng = tiny_engine();
    size_t token_splits = 0;  // token boundaries inside a character: the case to handle
    for (uint64_t seed = 0; seed < 50; ++seed) {
        GenerateRequest req = sampled_request(seed, 60);
        std::string streamed;
        std::vector<size_t> boundaries;
        req.on_text = [&](const std::string& piece) {
            streamed += piece;
            boundaries.push_back(streamed.size());
            return true;
        };
        const GenerateResult r = eng.generate(req);
        for (size_t b : boundaries)
            EXPECT_FALSE(splits_valid_character(r.text, b)) << "seed " << seed << " at byte " << b;
        size_t pos = 0;
        for (int32_t id : r.ids) {
            pos += eng.tokenizer().token_bytes(id).size();
            if (splits_valid_character(r.text, pos)) ++token_splits;
        }
    }
    EXPECT_GT(token_splits, 0u) << "no token ever ended inside a character; test proves nothing";
}

// A stop string ends generation, is not included, and is never streamed,
// even when it is split across two tokens.
TEST(EngineApi, StopStringSplitAcrossTokens) {
    const Engine& eng = tiny_engine();
    size_t tested = 0;
    for (uint64_t seed = 0; seed < 10; ++seed) {
        const GenerateResult full = eng.generate(sampled_request(seed));
        // Build a stop string from the last byte of token k and the first
        // byte of token k+1, so it can only be seen once both have arrived.
        for (size_t k = 0; k + 1 < full.ids.size() && k < 30; ++k) {
            const std::string a = eng.tokenizer().token_bytes(full.ids[k]);
            const std::string b = eng.tokenizer().token_bytes(full.ids[k + 1]);
            if (a.empty() || b.empty()) continue;
            const std::string stop = a.substr(a.size() - 1) + b.substr(0, 1);
            const size_t first = full.text.find(stop);
            ASSERT_NE(first, std::string::npos);

            GenerateRequest req = sampled_request(seed);
            req.stop = {stop};
            std::string streamed;
            req.on_text = [&](const std::string& piece) { streamed += piece; return true; };
            const GenerateResult r = eng.generate(req);
            EXPECT_EQ(r.finish, FinishReason::StopString);
            EXPECT_EQ(r.text, full.text.substr(0, first)) << "seed " << seed << " k " << k;
            EXPECT_EQ(streamed, r.text);
            EXPECT_EQ(streamed.find(stop), std::string::npos);
            ++tested;
            break;  // one stop string per seed is enough
        }
    }
    EXPECT_GE(tested, 5u);
}

TEST(EngineApi, EarliestOfSeveralStopStringsWins) {
    const Engine& eng = tiny_engine();
    const GenerateResult full = eng.generate(sampled_request(7));
    ASSERT_GE(full.text.size(), 20u);
    const std::string early = full.text.substr(4, 2);
    const std::string late = full.text.substr(15, 3);
    GenerateRequest req = sampled_request(7);
    req.stop = {late, early};
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(r.text, full.text.substr(0, full.text.find(early)));
}

TEST(EngineApi, StopsAtEndOfText) {
    const Engine& eng = tiny_engine();
    const int32_t eos = static_cast<int32_t>(eng.model().config().eos_token_id);
    size_t hit = 0;
    for (uint64_t seed = 0; seed < 60; ++seed) {
        const GenerateResult full = eng.generate(sampled_request(seed, 80));
        GenerateRequest req = sampled_request(seed, 80);
        req.stop_at_eos = true;
        const GenerateResult r = eng.generate(req);
        size_t pos = 0;
        while (pos < full.ids.size() && full.ids[pos] != eos) ++pos;
        if (pos == full.ids.size()) {
            EXPECT_EQ(r.ids, full.ids);
            EXPECT_EQ(r.finish, FinishReason::Length);
        } else {
            EXPECT_EQ(r.ids, std::vector<int32_t>(full.ids.begin(), full.ids.begin() + pos));
            EXPECT_EQ(r.finish, FinishReason::EndOfText);
            ++hit;
        }
    }
    EXPECT_GT(hit, 0u) << "end-of-text never sampled; test proves nothing";
}

TEST(EngineApi, CallbackCanCancel) {
    const Engine& eng = tiny_engine();
    GenerateRequest req = sampled_request(3, 60);
    size_t calls = 0;
    req.on_text = [&](const std::string&) { return ++calls < 2; };
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(r.finish, FinishReason::Cancelled);
    EXPECT_EQ(calls, 2u);
    EXPECT_LT(r.ids.size(), 60u);
}

TEST(EngineApi, TextPromptIsTokenized) {
    const Engine& eng = tiny_engine();
    // Text whose tokens all fall inside the tiny model's 320 ids (single
    // characters and the first merges of the SmolLM2 vocabulary).
    GenerateRequest req;
    req.prompt = "a b!?";
    req.max_tokens = 3;
    const std::vector<int32_t> expected = eng.tokenizer().encode("a b!?");
    for (int32_t id : expected) ASSERT_LT(id, 320);
    EXPECT_EQ(eng.generate(req).prompt_ids, expected);
}

TEST(EngineApi, RejectsBadRequests) {
    const Engine& eng = tiny_engine();
    GenerateRequest empty;
    EXPECT_THROW(eng.generate(empty), std::runtime_error);

    GenerateRequest bad_stop = sampled_request(1);
    bad_stop.stop = {""};
    EXPECT_THROW(eng.generate(bad_stop), std::runtime_error);

    GenerateRequest too_long = sampled_request(1, 200);  // tiny model: 128 positions
    EXPECT_THROW(eng.generate(too_long), std::runtime_error);

    GenerateRequest bad_id = sampled_request(1);
    bad_id.prompt_ids = {5, 999};
    EXPECT_THROW(eng.generate(bad_id), std::runtime_error);
}

// Requests from several threads at once are run one at a time and give the
// same results as running them alone. The thread pool must be on (tests
// default to one thread), since the pool is the shared part the lock protects.
// Without the lock this test races (ThreadSanitizer reports it) or hangs.
TEST(EngineApi, ConcurrentCallsGiveSameResults) {
    const Engine& eng = tiny_engine();
    set_num_threads(4);
    std::vector<std::vector<int32_t>> alone(4), together(4);
    for (size_t i = 0; i < 4; ++i) alone[i] = eng.generate(sampled_request(100 + i)).ids;
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 4; ++i)
        threads.emplace_back([&, i] { together[i] = eng.generate(sampled_request(100 + i)).ids; });
    for (std::thread& t : threads) t.join();
    set_num_threads(1);
    EXPECT_EQ(together, alone);
}
