#include "unicode.h"

#include <algorithm>

namespace engine {

namespace {

struct CodePointRange {
    uint32_t first;
    uint32_t last;
};

#include "unicode_tables.inc"

// REVIEW(binary-search): The tables are sorted, non-overlapping ranges, so a
// binary search finds the one range that could contain `cp` in about 10 steps
// instead of scanning all 660. std::upper_bound returns the first range that
// starts after cp; the range before it is the only candidate.
template <size_t N>
bool in_ranges(const CodePointRange (&ranges)[N], uint32_t cp) {
    const CodePointRange* end = ranges + N;
    const CodePointRange* it = std::upper_bound(
        ranges, end, cp, [](uint32_t value, const CodePointRange& r) { return value < r.first; });
    if (it == ranges) return false;
    --it;
    return cp <= it->last;
}

bool is_continuation(unsigned char b) { return (b & 0xC0) == 0x80; }

// Expected sequence length for a lead byte, or 0 if `b` cannot start one.
size_t sequence_length(unsigned char b) {
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) return 2;
    if (b >= 0xE0 && b <= 0xEF) return 3;
    if (b >= 0xF0 && b <= 0xF4) return 4;
    return 0;  // continuation byte, or a byte UTF-8 never uses (C0, C1, F5..FF)
}

}  // namespace

// REVIEW(utf8): UTF-8 stores a character in 1 to 4 bytes. The first byte's
// high bits say how many: 0xxxxxxx (1), 110xxxxx (2), 1110xxxx (3), 11110xxx
// (4). Every following byte looks like 10xxxxxx. The x bits, concatenated,
// are the code point. Some byte patterns are forbidden (a character encoded
// with more bytes than needed, or the surrogates D800..DFFF); we treat those as
// invalid, like any strict decoder.
DecodedChar decode_utf8(const std::string& s, size_t pos) {
    const auto b0 = static_cast<unsigned char>(s[pos]);
    const size_t len = sequence_length(b0);
    if (len == 1) return {b0, 1};
    if (len == 0 || pos + len > s.size()) return {kInvalidCodePoint, 1};

    uint32_t cp = b0 & (0xFF >> (len + 1));
    for (size_t i = 1; i < len; ++i) {
        const auto b = static_cast<unsigned char>(s[pos + i]);
        if (!is_continuation(b)) return {kInvalidCodePoint, 1};
        cp = (cp << 6) | (b & 0x3F);
    }
    static const uint32_t kMinForLength[] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < kMinForLength[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        return {kInvalidCodePoint, 1};
    return {cp, len};
}

bool is_letter(uint32_t cp) { return in_ranges(kLetterRanges, cp); }
bool is_number(uint32_t cp) { return in_ranges(kNumberRanges, cp); }

bool is_whitespace(uint32_t cp) {
    // The Unicode White_Space property: a short, fixed list.
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

size_t complete_utf8_prefix(const std::string& s) {
    // Walk back over at most 3 continuation bytes to the start of the last
    // character, then check whether all its bytes have arrived.
    size_t start = s.size();
    for (size_t back = 0; back < 4 && start > 0; ++back) {
        --start;
        const auto b = static_cast<unsigned char>(s[start]);
        if (!is_continuation(b)) {
            const size_t need = sequence_length(b);
            if (need > 1 && start + need > s.size()) return start;  // incomplete
            return s.size();
        }
    }
    return s.size();  // only continuation bytes: invalid, nothing to wait for
}

}  // namespace engine
