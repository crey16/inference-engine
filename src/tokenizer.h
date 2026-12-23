// Byte-level BPE tokenizer: text <-> token ids, matching Hugging Face's
// tokenizers library exactly for SmolLM2 (and GPT-2-style tokenizers like it).
// Reads tokenizer.bin, written by tools/export_tokenizer.py (docs/tokenizer.md).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine {

class Tokenizer {
public:
    explicit Tokenizer(const std::string& path);

    std::vector<int32_t> encode(const std::string& text) const;

    // Concatenates the tokens' bytes. The result is not guaranteed to be valid
    // UTF-8 (a token can hold part of a character); for whole sequences
    // produced by encode() it is the original text, minus any byte the
    // vocabulary has no token for (see docs/tokenizer.md).
    std::string decode(const std::vector<int32_t>& ids) const;

    const std::string& token_bytes(int32_t id) const;  // throws if out of range
    size_t vocab_size() const { return tokens_.size(); }
    bool splits_digits() const { return split_digits_; }

private:
    void encode_word(const std::string& word, std::vector<int32_t>& out) const;
    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;

    struct Merge {
        uint32_t rank;   // position in the merge list: lower merges first
        int32_t result;  // the token the pair becomes
    };

    std::vector<std::string> tokens_;           // id -> bytes
    std::array<int32_t, 256> byte_token_{};     // byte -> its single-byte token, or -1
    std::unordered_map<uint64_t, Merge> merges_;  // (left id, right id) packed into 64 bits
    std::vector<int32_t> special_;              // ids of special tokens, longest text first
    bool split_digits_ = false;                 // isolate every digit first (SmolLM2-Instruct)
};

// Splits text into the pieces BPE runs on, using GPT-2's rule:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// With split_digits, every number character (Unicode category N) is first cut
// out as its own piece and the rule runs on the text between them.
// Exposed for testing.
std::vector<std::string> pre_tokenize(const std::string& text, bool split_digits = false);

}  // namespace engine
