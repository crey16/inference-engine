// Tests for UTF-8 decoding and the Unicode character classes.
#include <gtest/gtest.h>

#include <string>

#include "unicode.h"

namespace engine {
namespace {

TEST(DecodeUtf8, OneToFourBytes) {
    const std::string s = "a\xC3\xA9\xE6\x97\xA5\xF0\x9F\x98\x80";  // a é 日 😀
    DecodedChar c = decode_utf8(s, 0);
    EXPECT_EQ(c.code_point, 0x61u);
    EXPECT_EQ(c.length, 1u);
    c = decode_utf8(s, 1);
    EXPECT_EQ(c.code_point, 0xE9u);
    EXPECT_EQ(c.length, 2u);
    c = decode_utf8(s, 3);
    EXPECT_EQ(c.code_point, 0x65E5u);
    EXPECT_EQ(c.length, 3u);
    c = decode_utf8(s, 6);
    EXPECT_EQ(c.code_point, 0x1F600u);
    EXPECT_EQ(c.length, 4u);
}

TEST(DecodeUtf8, InvalidBytesConsumeOneByte) {
    const char* bad[] = {
        "\x80",          // continuation byte with no lead
        "\xC0\x80",      // overlong encoding of 0
        "\xED\xA0\x80",  // surrogate D800
        "\xE6\x97",      // truncated 3-byte sequence
        "\xC3\x41",      // lead byte followed by a non-continuation
        "\xFF",          // never valid
    };
    for (const char* b : bad) {
        const DecodedChar c = decode_utf8(b, 0);
        EXPECT_EQ(c.code_point, kInvalidCodePoint) << "input byte " << int(uint8_t(b[0]));
        EXPECT_EQ(c.length, 1u);
    }
}

TEST(UnicodeClasses, LettersNumbersWhitespace) {
    EXPECT_TRUE(is_letter('a'));
    EXPECT_TRUE(is_letter(0xE9));     // é
    EXPECT_TRUE(is_letter(0x65E5));   // 日
    EXPECT_TRUE(is_letter(0x416));    // Ж
    EXPECT_FALSE(is_letter('1'));
    EXPECT_FALSE(is_letter('_'));
    EXPECT_FALSE(is_letter(0x1F600)); // 😀 is a symbol

    EXPECT_TRUE(is_number('7'));
    EXPECT_TRUE(is_number(0xBD));     // ½
    EXPECT_TRUE(is_number(0x2163));   // Ⅳ (Roman numeral)
    EXPECT_TRUE(is_number(0x663));    // ٣ (Arabic-Indic 3)
    EXPECT_FALSE(is_number('a'));

    EXPECT_TRUE(is_whitespace(' '));
    EXPECT_TRUE(is_whitespace('\n'));
    EXPECT_TRUE(is_whitespace(0xA0));   // no-break space
    EXPECT_TRUE(is_whitespace(0x3000)); // ideographic space
    EXPECT_FALSE(is_whitespace(0x200B)); // zero-width space is NOT White_Space
    EXPECT_FALSE(is_whitespace('x'));
}

TEST(CompleteUtf8Prefix, HoldsBackAPartialCharacter) {
    EXPECT_EQ(complete_utf8_prefix(""), 0u);
    EXPECT_EQ(complete_utf8_prefix("abc"), 3u);
    EXPECT_EQ(complete_utf8_prefix("ab\xF0\x9F\x98\x80"), 6u);  // complete 😀
    EXPECT_EQ(complete_utf8_prefix("ab\xF0\x9F\x98"), 2u);      // 3 of 4 bytes
    EXPECT_EQ(complete_utf8_prefix("ab\xF0"), 2u);              // lead byte only
    EXPECT_EQ(complete_utf8_prefix("ab\xC3"), 2u);
    EXPECT_EQ(complete_utf8_prefix("\x80\x80"), 2u);            // garbage: nothing to wait for
}

}  // namespace
}  // namespace engine
