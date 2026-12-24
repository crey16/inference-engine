// Tests for constrained output (src/constraint.h and its use in Engine).
#include <gtest/gtest.h>

#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "constraint.h"
#include "engine.h"
#include "sampler.h"
#include "test_paths.h"

using namespace engine;

namespace {

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::istringstream in(s);
    for (int32_t id; in >> id;) out.push_back(id);
    return out;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string part;
    std::istringstream in(s);
    while (std::getline(in, part, sep)) out.push_back(part);
    return out;
}

const Engine& tiny_engine() {
    static const Engine eng(test::kTinyModel, test::kTokenizer, test::backend());
    return eng;
}

}  // namespace

// ---- The trie on its own ----

TEST(ChoiceConstraint, AllowsOnlyContinuations) {
    ChoiceConstraint c({{5, 6}, {5, 7}, {9}});
    EXPECT_EQ(c.allowed(), (std::vector<int32_t>{5, 9}));
    EXPECT_FALSE(c.at_choice_end());
    c.advance(5);
    EXPECT_EQ(c.allowed(), (std::vector<int32_t>{6, 7}));
    EXPECT_FALSE(c.at_choice_end());
    c.advance(7);
    EXPECT_TRUE(c.finished());
    EXPECT_EQ(c.matched_choice(), 1);
    c.reset();
    c.advance(9);
    EXPECT_TRUE(c.finished());
    EXPECT_EQ(c.matched_choice(), 2);
}

// Choices given in any order: lookups still find every token.
TEST(ChoiceConstraint, ChoicesInDescendingOrder) {
    ChoiceConstraint c({{90, 3}, {70}, {50, 8}, {30}});
    EXPECT_EQ(c.allowed(), (std::vector<int32_t>{30, 50, 70, 90}));
    c.advance(90);
    c.advance(3);
    EXPECT_EQ(c.matched_choice(), 0);
    c.reset();
    c.advance(50);
    EXPECT_EQ(c.allowed(), (std::vector<int32_t>{8}));
}

TEST(ChoiceConstraint, ChoiceThatIsPrefixOfAnother) {
    ChoiceConstraint c({{1, 2, 3}, {1}, {1, 2}});
    c.advance(1);
    EXPECT_TRUE(c.at_choice_end());   // "1" is complete...
    EXPECT_FALSE(c.finished());       // ...but "1 2" and "1 2 3" continue it
    EXPECT_EQ(c.matched_choice(), 1);
    c.advance(2);
    EXPECT_EQ(c.matched_choice(), 2);
    c.advance(3);
    EXPECT_TRUE(c.finished());
    EXPECT_EQ(c.matched_choice(), 0);
    EXPECT_EQ(c.longest(), 3u);
}

TEST(ChoiceConstraint, RejectsBadInput) {
    EXPECT_THROW(ChoiceConstraint({}), std::runtime_error);
    EXPECT_THROW(ChoiceConstraint({{1}, {}}), std::runtime_error);
    EXPECT_THROW(ChoiceConstraint({{1, 2}, {1, 2}}), std::runtime_error);
    ChoiceConstraint c({{1, 2}});
    EXPECT_THROW(c.advance(2), std::runtime_error);
}

TEST(ChoiceConstraint, FromStringsUsesTheTokenizer) {
    Tokenizer tok(test::kTokenizer);
    ChoiceConstraint c = ChoiceConstraint::from_strings(tok, {" fold", " raise 12"});
    const std::vector<int32_t> fold = tok.encode(" fold");
    for (int32_t id : fold) c.advance(id);
    EXPECT_TRUE(c.finished());
    EXPECT_EQ(c.matched_choice(), 0);
}

// ---- The sampler with masked logits ----

TEST(SamplerMasking, MaskedTokensAreNeverCandidates) {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits = {1.0f, -inf, 0.5f, -inf, 2.0f};
    Sampler s({1.0f, 0, 1.0f, 0});
    const std::vector<Candidate> d = s.distribution(logits.data(), logits.size());
    ASSERT_EQ(d.size(), 3u);
    for (const Candidate& c : d) EXPECT_TRUE(c.id == 0 || c.id == 2 || c.id == 4);
    Sampler k({1.0f, 4, 1.0f, 0});  // top-k larger than the unmasked count
    EXPECT_EQ(k.distribution(logits.data(), logits.size()).size(), 3u);
    for (uint64_t seed = 0; seed < 2000; ++seed) {
        Sampler r({1.0f, 0, 1.0f, seed});
        const int32_t id = r.sample(logits.data(), logits.size());
        ASSERT_TRUE(id == 0 || id == 2 || id == 4);
    }
    const std::vector<float> all_masked = {-inf, -inf};
    EXPECT_THROW(s.distribution(all_masked.data(), 2), std::runtime_error);
}

// ---- Engine with choices ----

// Greedy constrained output equals Hugging Face generate() with
// prefix_allowed_tokens_fn (tools/make_constraint_reference.py).
TEST(ConstrainedEngine, MatchesHuggingFaceOnTinyModel) {
    const Engine& eng = tiny_engine();
    std::ifstream in(test::source_path("tests/fixtures/tiny/constraint_cases.tsv"));
    ASSERT_TRUE(in) << "missing constraint_cases.tsv";
    std::string line;
    size_t cases = 0;
    std::map<size_t, size_t> length_seen;  // choice length in tokens -> count
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split(line, '\t');
        ASSERT_EQ(f.size(), 4u) << line;
        GenerateRequest req;
        req.prompt_ids = parse_ids(f[0]);
        for (const std::string& c : split(f[1], ';')) req.choice_ids.push_back(parse_ids(c));
        const GenerateResult r = eng.generate(req);
        EXPECT_EQ(r.ids, parse_ids(f[2])) << line;
        EXPECT_EQ(r.choice, std::stoi(f[3])) << line;
        EXPECT_EQ(r.finish, FinishReason::Choice);
        ++length_seen[r.ids.size()];
        ++cases;
    }
    EXPECT_EQ(cases, 36u);
    EXPECT_GE(length_seen.size(), 3u) << "cases should end after choices of several lengths";
}

// Whatever the sampling settings, the output is exactly one of the choices.
TEST(ConstrainedEngine, OutputIsAlwaysAChoice) {
    const Engine& eng = tiny_engine();
    const std::vector<std::vector<int32_t>> choices = {
        {50}, {50, 51}, {50, 51, 52}, {60, 61, 62, 63}, {70}, {71, 50}};
    std::map<int, size_t> picked;
    size_t runs = 0;
    for (float temp : {0.0f, 0.5f, 1.0f, 3.0f, 10.0f}) {
        for (size_t top_k : {0u, 2u}) {
            for (float top_p : {1.0f, 0.5f}) {
                for (uint64_t seed = 0; seed < 50; ++seed) {
                    GenerateRequest req;
                    req.prompt_ids = {7, 8, 9, static_cast<int32_t>(seed % 300)};
                    req.choice_ids = choices;
                    req.sampling = {temp, top_k, top_p, seed};
                    const GenerateResult r = eng.generate(req);
                    ASSERT_EQ(r.finish, FinishReason::Choice);
                    ASSERT_GE(r.choice, 0);
                    ASSERT_EQ(r.ids, choices[static_cast<size_t>(r.choice)]);
                    EXPECT_EQ(r.text, [&] {
                        std::string s;
                        for (int32_t id : r.ids) s += eng.tokenizer().token_bytes(id);
                        return s;
                    }());
                    ++picked[r.choice];
                    ++runs;
                }
            }
        }
    }
    EXPECT_EQ(runs, 1000u);
    // With high temperatures every choice should come up, including the short
    // ones that end only when the model picks end-of-text.
    EXPECT_EQ(picked.size(), choices.size());
}

TEST(ConstrainedEngine, StreamsTheChoice) {
    const Engine& eng = tiny_engine();
    GenerateRequest req;
    req.prompt_ids = {3, 4, 5};
    req.choice_ids = {{100, 101, 102}, {200}};
    std::string streamed;
    req.on_text = [&](const std::string& piece) { streamed += piece; return true; };
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(streamed, r.text);
    EXPECT_FALSE(r.text.empty());
}

TEST(ConstrainedEngine, RejectsBadChoices) {
    const Engine& eng = tiny_engine();
    GenerateRequest req;
    req.prompt_ids = {3, 4};
    req.choice_ids = {{5}, {400}};  // tiny model has 320 tokens
    EXPECT_THROW(eng.generate(req), std::runtime_error);
    const int32_t eos = static_cast<int32_t>(eng.model().config().eos_token_id);
    req.choice_ids = {{5}, {6, eos}};
    EXPECT_THROW(eng.generate(req), std::runtime_error);
    req.choice_ids = {{5}, {5}};
    EXPECT_THROW(eng.generate(req), std::runtime_error);
}

// max_tokens does not cut a choice short: the limit is the longest choice.
TEST(ConstrainedEngine, IgnoresMaxTokens) {
    const Engine& eng = tiny_engine();
    GenerateRequest req;
    req.prompt_ids = {3, 4};
    req.choice_ids = {{10, 11, 12, 13}};
    req.max_tokens = 1;
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(r.ids, (std::vector<int32_t>{10, 11, 12, 13}));
    EXPECT_EQ(r.choice, 0);
}
