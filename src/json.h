// A small JSON value with a strict parser and a writer, enough for the HTTP
// API (src/server.*). Written by hand: no external library in the engine.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace engine {

// REVIEW(json): JSON has six kinds of value. This class holds any of them;
// only the member that matches kind() is meaningful. Objects use std::map
// (keys sorted, duplicate keys rejected by the parser).
class Json {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object };
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    Json() = default;  // null
    Json(bool b) : kind_(Kind::Bool), bool_(b) {}                       // NOLINT
    Json(double n) : kind_(Kind::Number), number_(n) {}                 // NOLINT
    Json(int n) : Json(static_cast<double>(n)) {}                       // NOLINT
    Json(size_t n) : Json(static_cast<double>(n)) {}                    // NOLINT
    Json(const char* s) : kind_(Kind::String), string_(s) {}            // NOLINT
    Json(std::string s) : kind_(Kind::String), string_(std::move(s)) {} // NOLINT
    Json(Array a) : kind_(Kind::Array), array_(std::move(a)) {}         // NOLINT
    Json(Object o) : kind_(Kind::Object), object_(std::move(o)) {}      // NOLINT

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }

    // Typed access; each throws std::runtime_error naming `what` if the kind differs.
    bool as_bool(const char* what = "value") const;
    double as_number(const char* what = "value") const;
    const std::string& as_string(const char* what = "value") const;
    const Array& as_array(const char* what = "value") const;
    const Object& as_object(const char* what = "value") const;

    // For objects: the member, or nullptr if absent (or if this is not an object).
    const Json* find(const std::string& key) const;

    // Compact JSON text. Non-ASCII is written as UTF-8; control characters,
    // quotes and backslashes are escaped. Numbers that are whole are written
    // without a decimal point. Invalid UTF-8 in strings is replaced by U+FFFD
    // so the output is always valid JSON.
    std::string dump() const;

    // Parses a complete JSON text (RFC 8259). Throws std::runtime_error with
    // the byte offset on any error, including trailing garbage, nesting deeper
    // than 64, duplicate object keys, and invalid UTF-8 or \u escapes.
    static Json parse(const std::string& text);

private:
    Kind kind_ = Kind::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    Array array_;
    Object object_;
};

}  // namespace engine
