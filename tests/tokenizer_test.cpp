// Tests for the BPE tokenizer against Hugging Face's own output.
#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_paths.h"
#include "tokenizer.h"

namespace engine {
namespace {

using Ids = std::vector<int32_t>;
using Pieces = std::vector<std::string>;

class SmolTokenizer : public ::testing::Test {
protected:
    static void SetUpTestSuite() { tok_ = new Tokenizer(test::kTokenizer); }
    static void TearDownTestSuite() { delete tok_; }
    static Tokenizer* tok_;
};
Tokenizer* SmolTokenizer::tok_ = nullptr;

struct Case {
    std::string text;
    Ids ids;
};

std::string from_hex(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2)
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    return out;
}

// cases.tsv: "<text as hex>\t<space-separated ids>", written by
// tools/export_tokenizer.py from Hugging Face's tokenizer.
std::vector<Case> load_cases(const std::string& path = test::kTokenizerCases) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Case> cases;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        Case c;
        c.text = from_hex(line.substr(0, tab));
        std::istringstream ids(line.substr(tab + 1));
        for (int32_t id; ids >> id;) c.ids.push_back(id);
        cases.push_back(std::move(c));
    }
    return cases;
}

TEST_F(SmolTokenizer, LoadsWholeVocabulary) {
    EXPECT_EQ(tok_->vocab_size(), 49152u);
    EXPECT_EQ(tok_->token_bytes(0), "<|endoftext|>");
}

// REVIEW(exact-match): Unlike the forward pass, a tokenizer has no rounding:
// it is either right or wrong. So this test demands identical ids, on texts
// chosen to hit every rule (contractions, digits, whitespace runs, emoji,
// non-Latin scripts, special tokens, bytes with no token) plus 400 random
// strings, 600 number-heavy random strings and real files.
TEST_F(SmolTokenizer, MatchesHuggingFaceOnAllCases) {
    const std::vector<Case> cases = load_cases();
    ASSERT_GT(cases.size(), 1000u);
    size_t failures = 0;
    for (const Case& c : cases) {
        const Ids ours = tok_->encode(c.text);
        if (ours != c.ids && ++failures <= 5) {
            ADD_FAILURE() << "text: " << ::testing::PrintToString(c.text)
                          << "\n  ours: " << ::testing::PrintToString(ours)
                          << "\n  HF:   " << ::testing::PrintToString(c.ids);
        }
    }
    EXPECT_EQ(failures, 0u) << "of " << cases.size() << " cases";
}

// SmolLM2's tokenizer.json isolates every number character before the GPT-2
// rule (its "Digits" step). The file records that, and it changes real ids.
TEST_F(SmolTokenizer, SplitsDigits) {
    EXPECT_TRUE(tok_->splits_digits());
    EXPECT_EQ(tok_->encode(" \n2").size(), 2u);  // " \n" stays one token before a digit
}

TEST(PreTokenize, DigitSplitChangesWhitespaceBeforeNumbers) {
    EXPECT_EQ(pre_tokenize(" \n2"), (std::vector<std::string>{" ", "\n", "2"}));
    EXPECT_EQ(pre_tokenize(" \n2", true), (std::vector<std::string>{" \n", "2"}));
    EXPECT_EQ(pre_tokenize("x 123", true), (std::vector<std::string>{"x", " ", "1", "2", "3"}));
    EXPECT_EQ(pre_tokenize("a\xC2\xBD" "b", true),  // "½" is a number character too
              (std::vector<std::string>{"a", "\xC2\xBD", "b"}));
}

TEST_F(SmolTokenizer, KnownPrompt) {
    // Same ids the model exporter printed for this prompt.
    EXPECT_EQ(tok_->encode("The capital of France is"), (Ids{504, 3575, 282, 4649, 314}));
}

TEST_F(SmolTokenizer, DecodeInvertsEncode) {
    for (const std::string text :
         {"Hello, world!", "  spaces   everywhere  ", "héllo naïve 日本語 😀👍🏽",
          "<|im_start|>user\nHi<|im_end|>", "def f(x):\n\treturn x ** 2\n"}) {
        EXPECT_EQ(tok_->decode(tok_->encode(text)), text);
    }
}

TEST_F(SmolTokenizer, SpecialTokensAreSingleIds) {
    EXPECT_EQ(tok_->encode("<|im_start|>"), (Ids{1}));
    EXPECT_EQ(tok_->encode("<|endoftext|>"), (Ids{0}));
    const Ids ids = tok_->encode("a<|im_end|>b");
    ASSERT_EQ(ids.size(), 3u);
    EXPECT_EQ(ids[1], 2);
    // An incomplete special token is ordinary text.
    EXPECT_GT(tok_->encode("<|im_end").size(), 1u);
}

TEST_F(SmolTokenizer, BadIdsThrow) {
    EXPECT_THROW(tok_->decode({49152}), std::runtime_error);
    EXPECT_THROW(tok_->decode({-1}), std::runtime_error);
}

TEST(TokenizerFile, RejectsNonTokenizerFile) {
    EXPECT_THROW(Tokenizer(test::source_path("CMakeLists.txt")), std::runtime_error);
    EXPECT_THROW(Tokenizer("/nonexistent/tokenizer.bin"), std::runtime_error);
}

TEST(PreTokenize, WordsKeepTheirLeadingSpace) {
    EXPECT_EQ(pre_tokenize("Hello world"), (Pieces{"Hello", " world"}));
    EXPECT_EQ(pre_tokenize("Hello, world!"), (Pieces{"Hello", ",", " world", "!"}));
}

TEST(PreTokenize, Contractions) {
    EXPECT_EQ(pre_tokenize("don't"), (Pieces{"don", "'t"}));
    EXPECT_EQ(pre_tokenize("we'll"), (Pieces{"we", "'ll"}));
    EXPECT_EQ(pre_tokenize("DON'T"), (Pieces{"DON", "'", "T"}));  // case-sensitive
}

TEST(PreTokenize, NumbersAndSymbolsAreSeparateRuns) {
    EXPECT_EQ(pre_tokenize("x2 2026!!"), (Pieces{"x", "2", " 2026", "!!"}));
    EXPECT_EQ(pre_tokenize("a --> b"), (Pieces{"a", " -->", " b"}));
}

TEST(PreTokenize, WhitespaceRunGivesLastSpaceToNextWord) {
    EXPECT_EQ(pre_tokenize("a   b"), (Pieces{"a", "  ", " b"}));
    // The last "\n" is still held back, but only a plain space can join a word,
    // so it becomes a piece of its own (checked against Hugging Face).
    EXPECT_EQ(pre_tokenize("a\n\nb"), (Pieces{"a", "\n", "\n", "b"}));
    EXPECT_EQ(pre_tokenize("end  "), (Pieces{"end", "  "}));        // at the end: keep all
    EXPECT_EQ(pre_tokenize("a \nb"), (Pieces{"a", " ", "\n", "b"}));
}

TEST(PreTokenize, PiecesConcatenateToInput) {
    const std::string text = "Mixed: 日本 text, 42 nums\t\ttabs 😀 and   more\n";
    std::string joined;
    for (const std::string& p : pre_tokenize(text)) joined += p;
    EXPECT_EQ(joined, text);
}

}  // namespace
}  // namespace engine
