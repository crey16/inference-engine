// UTF-8 decoding and the Unicode character classes the tokenizer needs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace engine {

// Returned for a byte that does not start a valid UTF-8 sequence.
constexpr uint32_t kInvalidCodePoint = 0xFFFFFFFF;

struct DecodedChar {
    uint32_t code_point;  // kInvalidCodePoint if the bytes at `pos` are not valid UTF-8
    size_t length;        // bytes consumed: 1 to 4 (1 for an invalid byte)
};

// Decodes the character starting at s[pos]. Requires pos < s.size().
DecodedChar decode_utf8(const std::string& s, size_t pos);

bool is_letter(uint32_t cp);      // Unicode category L*  (regex \p{L})
bool is_number(uint32_t cp);      // Unicode category N*  (regex \p{N})
bool is_whitespace(uint32_t cp);  // Unicode White_Space (regex \s)

// Length of the longest prefix of `s` that does not end in the middle of a
// UTF-8 character. Used when printing tokens one at a time: a token can end
// partway through a multi-byte character, which must wait for the next token.
size_t complete_utf8_prefix(const std::string& s);

}  // namespace engine
