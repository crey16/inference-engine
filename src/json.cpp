#include "json.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace engine {

namespace {

[[noreturn]] void type_error(const char* what, const char* expected) {
    throw std::runtime_error(std::string(what) + " must be " + expected);
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Length of the valid UTF-8 sequence starting at s[i], or 0 if invalid
// (overlong forms, surrogates and values above U+10FFFF are invalid).
size_t utf8_length(const std::string& s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    if (c < 0x80) return 1;
    size_t n;
    uint32_t cp;
    if (c >= 0xC2 && c <= 0xDF) { n = 2; cp = c & 0x1F; }
    else if (c >= 0xE0 && c <= 0xEF) { n = 3; cp = c & 0x0F; }
    else if (c >= 0xF0 && c <= 0xF4) { n = 4; cp = c & 0x07; }
    else return 0;
    if (i + n > s.size()) return 0;
    for (size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (b(i + k) & 0x3F);
    }
    if ((n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF))
        return 0;
    return n;
}

void dump_string(std::string& out, const std::string& s) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; ++i; continue;
            case '\\': out += "\\\\"; ++i; continue;
            case '\n': out += "\\n"; ++i; continue;
            case '\r': out += "\\r"; ++i; continue;
            case '\t': out += "\\t"; ++i; continue;
            default: break;
        }
        if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
            ++i;
            continue;
        }
        const size_t n = utf8_length(s, i);
        if (n == 0) {
            out += "\xEF\xBF\xBD";  // U+FFFD for an invalid byte
            ++i;
        } else {
            out.append(s, i, n);
            i += n;
        }
    }
    out += '"';
}

void dump_value(std::string& out, const Json& v) {
    switch (v.kind()) {
        case Json::Kind::Null: out += "null"; break;
        case Json::Kind::Bool: out += v.as_bool() ? "true" : "false"; break;
        case Json::Kind::Number: {
            const double d = v.as_number();
            if (!std::isfinite(d)) {
                out += "null";  // JSON has no infinity or NaN
            } else if (d == std::floor(d) && std::fabs(d) < 1e15) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%.0f", d);
                out += buf;
            } else {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%.17g", d);
                out += buf;
            }
            break;
        }
        case Json::Kind::String: dump_string(out, v.as_string()); break;
        case Json::Kind::Array: {
            out += '[';
            bool first = true;
            for (const Json& e : v.as_array()) {
                if (!first) out += ',';
                first = false;
                dump_value(out, e);
            }
            out += ']';
            break;
        }
        case Json::Kind::Object: {
            out += '{';
            bool first = true;
            for (const auto& [k, e] : v.as_object()) {
                if (!first) out += ',';
                first = false;
                dump_string(out, k);
                out += ':';
                dump_value(out, e);
            }
            out += '}';
            break;
        }
    }
}

// REVIEW(recursive-descent): One function per grammar rule (value, object,
// array, string, number); each reads its piece and returns the position after
// it. Nesting is recursion, so depth is limited to keep a hostile input from
// overflowing the stack.
class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}

    Json document() {
        skip_ws();
        Json v = value(0);
        skip_ws();
        if (pos_ != s_.size()) fail("unexpected text after the value");
        return v;
    }

private:
    static constexpr int kMaxDepth = 64;

    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error("invalid JSON at byte " + std::to_string(pos_) + ": " + why);
    }
    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }
    bool literal(const char* word) {
        const std::string w(word);
        if (s_.compare(pos_, w.size(), w) != 0) return false;
        pos_ += w.size();
        return true;
    }

    Json value(int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        if (pos_ >= s_.size()) fail("unexpected end");
        const char c = s_[pos_];
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') return Json(string());
        if (c == '-' || (c >= '0' && c <= '9')) return Json(number());
        if (literal("true")) return Json(true);
        if (literal("false")) return Json(false);
        if (literal("null")) return Json();
        fail("unexpected character");
    }

    Json object(int depth) {
        ++pos_;  // {
        Json::Object obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return Json(std::move(obj));
        }
        for (;;) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') fail("expected a key");
            std::string key = string();
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') fail("expected ':'");
            ++pos_;
            skip_ws();
            Json v = value(depth + 1);
            if (!obj.emplace(std::move(key), std::move(v)).second) fail("duplicate key");
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return Json(std::move(obj)); }
            fail("expected ',' or '}'");
        }
    }

    Json array(int depth) {
        ++pos_;  // [
        Json::Array arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return Json(std::move(arr));
        }
        for (;;) {
            skip_ws();
            arr.push_back(value(depth + 1));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return Json(std::move(arr)); }
            fail("expected ',' or ']'");
        }
    }

    uint32_t hex4() {
        if (pos_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad hex digit in \\u escape");
        }
        return v;
    }

    // REVIEW(surrogates): \u escapes are UTF-16 units. A character above
    // U+FFFF is written as two of them, a "surrogate pair" (D800-DBFF then
    // DC00-DFFF), and must be recombined into one code point before encoding
    // it as UTF-8. A lone surrogate is an error.
    std::string string() {
        ++pos_;  // opening quote
        std::string out;
        for (;;) {
            if (pos_ >= s_.size()) fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == '"') { ++pos_; return out; }
            if (c < 0x20) fail("control character in string");
            if (c == '\\') {
                ++pos_;
                if (pos_ >= s_.size()) fail("unterminated escape");
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (s_.compare(pos_, 2, "\\u") != 0) fail("lone high surrogate");
                            pos_ += 2;
                            const uint32_t lo = hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) fail("bad low surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            fail("lone low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: fail("unknown escape");
                }
                continue;
            }
            const size_t n = utf8_length(s_, pos_);
            if (n == 0) fail("invalid UTF-8");
            out.append(s_, pos_, n);
            pos_ += n;
        }
    }

    double number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        auto digits = [&] {
            const size_t d = pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            return pos_ - d;
        };
        if (pos_ < s_.size() && s_[pos_] == '0') {
            ++pos_;  // no leading zeros
        } else if (digits() == 0) {
            fail("bad number");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (digits() == 0) fail("bad number");
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (digits() == 0) fail("bad number");
        }
        const std::string text = s_.substr(start, pos_ - start);
        const double d = std::strtod(text.c_str(), nullptr);
        if (!std::isfinite(d)) fail("number out of range");
        return d;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

}  // namespace

bool Json::as_bool(const char* what) const {
    if (kind_ != Kind::Bool) type_error(what, "true or false");
    return bool_;
}
double Json::as_number(const char* what) const {
    if (kind_ != Kind::Number) type_error(what, "a number");
    return number_;
}
const std::string& Json::as_string(const char* what) const {
    if (kind_ != Kind::String) type_error(what, "a string");
    return string_;
}
const Json::Array& Json::as_array(const char* what) const {
    if (kind_ != Kind::Array) type_error(what, "an array");
    return array_;
}
const Json::Object& Json::as_object(const char* what) const {
    if (kind_ != Kind::Object) type_error(what, "an object");
    return object_;
}

const Json* Json::find(const std::string& key) const {
    if (kind_ != Kind::Object) return nullptr;
    const auto it = object_.find(key);
    return it == object_.end() ? nullptr : &it->second;
}

std::string Json::dump() const {
    std::string out;
    dump_value(out, *this);
    return out;
}

Json Json::parse(const std::string& text) { return Parser(text).document(); }

}  // namespace engine
