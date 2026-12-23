#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

#include "unicode.h"

namespace engine {

namespace {

// Reads little-endian fields from an in-memory file, checking every read
// against the end so a truncated or corrupt file fails cleanly.
class Reader {
public:
    explicit Reader(const std::string& bytes) : bytes_(bytes) {}

    uint32_t u32() {
        need(4);
        uint32_t v;
        std::memcpy(&v, bytes_.data() + pos_, 4);
        pos_ += 4;
        return v;
    }
    std::string str(size_t n) {
        need(n);
        std::string s = bytes_.substr(pos_, n);
        pos_ += n;
        return s;
    }
    bool at_end() const { return pos_ == bytes_.size(); }

private:
    void need(size_t n) const {
        if (n > bytes_.size() - pos_) throw std::runtime_error("tokenizer file is truncated");
    }
    const std::string& bytes_;
    size_t pos_ = 0;
};

// REVIEW(hash-key): The merge table is looked up by a PAIR of token ids. Two
// 32-bit ids fit in one 64-bit integer (left in the high half, right in the
// low half), and std::unordered_map already knows how to hash a uint64_t, so
// no custom hash for a pair type is needed.
uint64_t pair_key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
           static_cast<uint32_t>(right);
}

enum class CharClass { Letter, Number, Space, Other };

CharClass classify(uint32_t cp) {
    if (cp == kInvalidCodePoint) return CharClass::Other;  // a stray byte
    if (is_letter(cp)) return CharClass::Letter;
    if (is_number(cp)) return CharClass::Number;
    if (is_whitespace(cp)) return CharClass::Space;
    return CharClass::Other;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    Reader r(bytes);
    if (r.str(4) != "ITOK") throw std::runtime_error(path + " is not a tokenizer file");
    const uint32_t version = r.u32();
    if (version != 1 && version != 2) throw std::runtime_error("unsupported tokenizer file version");
    if (version == 2) {  // version 2 adds a flags word
        const uint32_t flags = r.u32();
        if (flags & ~1u) throw std::runtime_error("tokenizer file has unknown flags");
        split_digits_ = (flags & 1u) != 0;
    }

    const uint32_t n_tokens = r.u32();
    tokens_.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) tokens_.push_back(r.str(r.u32()));

    auto check_id = [&](uint32_t id) {
        if (id >= n_tokens) throw std::runtime_error("tokenizer file has a bad token id");
        return static_cast<int32_t>(id);
    };

    const uint32_t n_merges = r.u32();
    merges_.reserve(n_merges);
    for (uint32_t rank = 0; rank < n_merges; ++rank) {
        const int32_t left = check_id(r.u32());
        const int32_t right = check_id(r.u32());
        const int32_t result = check_id(r.u32());
        merges_.emplace(pair_key(left, right), Merge{rank, result});  // first (lowest) rank wins
    }

    const uint32_t n_special = r.u32();
    for (uint32_t i = 0; i < n_special; ++i) special_.push_back(check_id(r.u32()));
    if (!r.at_end()) throw std::runtime_error("tokenizer file has trailing data");

    // Longest first, so "<|endoftext|>" would win over a hypothetical "<|end".
    std::stable_sort(special_.begin(), special_.end(), [&](int32_t a, int32_t b) {
        return tokens_[a].size() > tokens_[b].size();
    });

    byte_token_.fill(-1);
    for (uint32_t id = 0; id < n_tokens; ++id) {
        const bool is_special = std::find(special_.begin(), special_.end(),
                                          static_cast<int32_t>(id)) != special_.end();
        if (tokens_[id].size() == 1 && !is_special)
            byte_token_[static_cast<unsigned char>(tokens_[id][0])] = static_cast<int32_t>(id);
    }
}

namespace {

// REVIEW(pre-tokenize): BPE never merges across these pieces, so this rule
// decides where token boundaries CAN fall. The regex's alternatives are tried
// in order at each position and the first that matches wins; this scanner
// checks them in the same order:
//   1. English contractions: 's 't 're 've 'm 'll 'd
//   2. an optional single space, then a run of letters    (" world")
//   3. an optional single space, then a run of digits     (" 2026")
//   4. an optional single space, then a run of other symbols (" ->")
//   5. whitespace not followed by a non-space: a run of spaces before a word
//      gives up its LAST space, so the word can take it via rule 2
//   6. any remaining whitespace
// Rule 5 is why "a   b" splits as "a", "  ", " b": the word keeps its usual
// leading-space token instead of becoming a different, rarer token.
std::vector<std::string> gpt2_split(const std::string& text) {
    std::vector<uint32_t> cps;     // code points
    std::vector<size_t> offsets;   // byte offset of each code point, plus the end
    for (size_t pos = 0; pos < text.size();) {
        const DecodedChar c = decode_utf8(text, pos);
        cps.push_back(c.code_point);
        offsets.push_back(pos);
        pos += c.length;
    }
    offsets.push_back(text.size());

    const size_t n = cps.size();
    auto cls = [&](size_t j) { return classify(cps[j]); };
    std::vector<std::string> pieces;
    auto emit = [&](size_t from, size_t to) {
        pieces.push_back(text.substr(offsets[from], offsets[to] - offsets[from]));
        return to;
    };

    size_t i = 0;
    while (i < n) {
        // 1. Contractions (case-sensitive, as in GPT-2).
        if (cps[i] == '\'' && i + 1 < n) {
            const uint32_t a = cps[i + 1];
            if (a == 's' || a == 't' || a == 'm' || a == 'd') { i = emit(i, i + 2); continue; }
            if (i + 2 < n) {
                const uint32_t b = cps[i + 2];
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    i = emit(i, i + 3);
                    continue;
                }
            }
        }

        // 2-4. Optional space, then a run of one class.
        bool matched = false;
        for (CharClass want : {CharClass::Letter, CharClass::Number, CharClass::Other}) {
            size_t start;
            if (cps[i] == ' ' && i + 1 < n && cls(i + 1) == want) start = i + 1;
            else if (cls(i) == want) start = i;
            else continue;
            size_t end = start;
            while (end < n && cls(end) == want) ++end;
            i = emit(i, end);
            matched = true;
            break;
        }
        if (matched) continue;

        // 5-6. Whitespace (the only class left).
        size_t end = i;
        while (end < n && cls(end) == CharClass::Space) ++end;
        if (end < n && end - i >= 2) --end;  // leave the last space for the next word
        i = emit(i, end);
    }
    return pieces;
}

}  // namespace

// REVIEW(split-digits): SmolLM2-Instruct's tokenizer runs a "Digits" step
// before the GPT-2 rule: every number character becomes its own piece, and
// the GPT-2 rule then runs separately on each stretch of text between them.
// This changes more than numbers: in " \n2" the stretch " \n" now ends at the
// digit, so rule 5 keeps the space and newline together (one token "ĠĊ")
// instead of splitting them. The base model's tokenizer has no such step.
std::vector<std::string> pre_tokenize(const std::string& text, bool split_digits) {
    if (!split_digits) return gpt2_split(text);
    std::vector<std::string> out;
    size_t stretch = 0;  // start of the current non-digit stretch
    for (size_t pos = 0; pos < text.size();) {
        const DecodedChar c = decode_utf8(text, pos);
        if (is_number(c.code_point)) {
            for (std::string& piece : gpt2_split(text.substr(stretch, pos - stretch)))
                out.push_back(std::move(piece));
            out.push_back(text.substr(pos, c.length));
            stretch = pos + c.length;
        }
        pos += c.length;
    }
    for (std::string& piece : gpt2_split(text.substr(stretch))) out.push_back(std::move(piece));
    return out;
}


// REVIEW(bpe): Byte-pair encoding. Start with one token per byte, then
// repeatedly find the adjacent pair whose merge rule has the LOWEST rank
// (rules learned earlier in training come first) and replace it with the
// merged token. Stop when no adjacent pair has a rule. Ties (the same pair
// twice) go to the leftmost. This is O(n^2) in the piece's length, which is
// fine because pieces are words; a heap would make it O(n log n).
void Tokenizer::encode_word(const std::string& word, std::vector<int32_t>& out) const {
    std::vector<int32_t> syms;
    syms.reserve(word.size());
    for (unsigned char b : word) {
        const int32_t id = byte_token_[b];
        if (id >= 0) syms.push_back(id);  // bytes with no token are dropped, as in HF
    }

    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const auto it = merges_.find(pair_key(syms[i], syms[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best = i;
            }
        }
        if (best_rank == std::numeric_limits<uint32_t>::max()) break;
        syms[best] = merges_.at(pair_key(syms[best], syms[best + 1])).result;
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

void Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    for (const std::string& piece : pre_tokenize(text, split_digits_)) encode_word(piece, out);
}

// REVIEW(special-tokens): Special tokens such as <|im_start|> are found in the
// raw text FIRST and become their id directly; they never go through the
// pre-tokenizer or BPE. Only the text between them is tokenized normally.
// Without this, "<|im_start|>" would be split into "<|", "im", "_start", ...
std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    size_t segment_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        int32_t found = -1;
        for (int32_t id : special_) {  // longest first, so the first hit is the longest
            const std::string& s = tokens_[id];
            if (text.compare(pos, s.size(), s) == 0) {
                found = id;
                break;
            }
        }
        if (found < 0) {
            ++pos;
            continue;
        }
        encode_ordinary(text.substr(segment_start, pos - segment_start), out);
        out.push_back(found);
        pos += tokens_[found].size();
        segment_start = pos;
    }
    encode_ordinary(text.substr(segment_start), out);
    return out;
}

const std::string& Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size())
        throw std::runtime_error("token id out of range");
    return tokens_[static_cast<size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += token_bytes(id);
    return out;
}

}  // namespace engine
