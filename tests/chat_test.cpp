// The chat format must equal Hugging Face's apply_chat_template, character
// for character and token for token (tools/make_chat_cases.py).
#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "chat.h"
#include "test_paths.h"
#include "tokenizer.h"

using namespace engine;

namespace {

std::string from_hex(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2)
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    return out;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string part;
    std::istringstream in(s);
    while (std::getline(in, part, sep)) out.push_back(part);
    if (!s.empty() && s.back() == sep) out.push_back("");
    return out;
}

}  // namespace

TEST(ChatFormat, MatchesHuggingFaceTemplate) {
    const Tokenizer tok(test::kTokenizer);  // SmolLM2 base and Instruct share one tokenizer
    std::ifstream in(test::source_path("tests/fixtures/smollm2-instruct-chat.tsv"));
    ASSERT_TRUE(in);
    std::string line;
    size_t cases = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split(line, '\t');
        ASSERT_EQ(f.size(), 4u) << line;
        std::vector<ChatMessage> messages;
        for (const std::string& m : split(f[0], ',')) {
            const size_t colon = m.find(':');
            messages.push_back({from_hex(m.substr(0, colon)), from_hex(m.substr(colon + 1))});
        }
        const std::string text = format_chat(messages, f[1] == "1");
        EXPECT_EQ(text, from_hex(f[2]));
        std::vector<int32_t> ids;
        std::istringstream id_stream(f[3]);
        for (int32_t id; id_stream >> id;) ids.push_back(id);
        EXPECT_EQ(tok.encode(text), ids) << text;
        ++cases;
    }
    EXPECT_EQ(cases, 12u);
}

TEST(ChatFormat, DefaultSystemMessageOnlyWhenNoneGiven) {
    const std::string with = format_chat({{"system", "S"}, {"user", "U"}});
    EXPECT_EQ(with, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
                    "<|im_start|>assistant\n");
    const std::string without = format_chat({{"user", "U"}}, false);
    EXPECT_EQ(without.find("<|im_start|>system\nYou are a helpful AI assistant named SmolLM"), 0u);
    EXPECT_EQ(format_chat({}, false), "");
}
