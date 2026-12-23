// Tests for the JSON parser and writer (src/json.h).
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "json.h"

using namespace engine;

TEST(JsonParse, AllKinds) {
    const Json v = Json::parse(
        R"( {"a": [1, -2.5, 3e2, true, false, null], "b": {"c": "d"}, "e": ""} )");
    const Json::Array& a = v.find("a")->as_array();
    ASSERT_EQ(a.size(), 6u);
    EXPECT_EQ(a[0].as_number(), 1.0);
    EXPECT_EQ(a[1].as_number(), -2.5);
    EXPECT_EQ(a[2].as_number(), 300.0);
    EXPECT_TRUE(a[3].as_bool());
    EXPECT_FALSE(a[4].as_bool());
    EXPECT_TRUE(a[5].is_null());
    EXPECT_EQ(v.find("b")->find("c")->as_string(), "d");
    EXPECT_EQ(v.find("e")->as_string(), "");
    EXPECT_EQ(v.find("missing"), nullptr);
    EXPECT_EQ(Json::parse("[]").as_array().size(), 0u);
    EXPECT_EQ(Json::parse("{}").as_object().size(), 0u);
    EXPECT_EQ(Json::parse("0").as_number(), 0.0);
    EXPECT_EQ(Json::parse("-0.125E+1").as_number(), -1.25);
}

TEST(JsonParse, StringEscapesAndUnicode) {
    EXPECT_EQ(Json::parse(R"("a\"b\\c\/d\n\t\r\b\f")").as_string(), "a\"b\\c/d\n\t\r\b\f");
    EXPECT_EQ(Json::parse(R"("\u00e9\u4e2d")").as_string(), "\xC3\xA9\xE4\xB8\xAD");  // é中
    EXPECT_EQ(Json::parse(R"("\ud83d\ude00")").as_string(), "\xF0\x9F\x98\x80");      // 😀 pair
    EXPECT_EQ(Json::parse("\"caf\xC3\xA9 \xF0\x9F\x83\x8F\"").as_string(), "caf\xC3\xA9 \xF0\x9F\x83\x8F");
}

TEST(JsonParse, RejectsInvalid) {
    for (const char* bad : {
             "", " ", "{", "[1,]", "{\"a\":1,}", "{'a':1}", "{\"a\" 1}", "[1 2]", "01", "1.",
             ".5", "-", "1e", "+1", "tru", "nul", "\"abc", "\"a\nb\"", "\"\\x\"", "\"\\u12\"",
             "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"", "1 2", "{\"a\":1,\"a\":2}",
             "1e999", "NaN", "\"\xC3\"", "\"\xC0\xAF\"", "\"\xED\xA0\x80\"", "\"\xF5\x80\x80\x80\""}) {
        EXPECT_THROW(Json::parse(bad), std::runtime_error) << "accepted: " << bad;
    }
}

TEST(JsonParse, DepthLimit) {
    EXPECT_NO_THROW(Json::parse(std::string(60, '[') + std::string(60, ']')));
    EXPECT_THROW(Json::parse(std::string(100000, '[')), std::runtime_error);
}

TEST(JsonDump, EscapesAndRoundTrips) {
    Json::Object o;
    o["text"] = Json(std::string("quote\" back\\ nl\n tab\t ctl\x01 caf\xC3\xA9 \xF0\x9F\x98\x80"));
    o["n"] = Json(3);
    o["x"] = Json(0.5);
    o["neg"] = Json(-7.25);
    o["list"] = Json(Json::Array{Json(true), Json(), Json("s")});
    const Json v(o);
    const std::string text = v.dump();
    EXPECT_EQ(text,
              "{\"list\":[true,null,\"s\"],\"n\":3,\"neg\":-7.25,"
              "\"text\":\"quote\\\" back\\\\ nl\\n tab\\t ctl\\u0001 caf\xC3\xA9 \xF0\x9F\x98\x80\",\"x\":0.5}");
    EXPECT_EQ(Json::parse(text).dump(), text);
}

TEST(JsonDump, InvalidUtf8BecomesReplacementCharacter) {
    // Generated text can stop inside a character; the output must stay valid JSON.
    const std::string dumped = Json(std::string("ok\xE2\x82")).dump();
    EXPECT_EQ(dumped, "\"ok\xEF\xBF\xBD\xEF\xBF\xBD\"");
    EXPECT_NO_THROW(Json::parse(dumped));
}

TEST(JsonAccess, TypeErrorsNameTheField) {
    const Json v = Json::parse(R"({"max_tokens": "ten"})");
    try {
        v.find("max_tokens")->as_number("max_tokens");
        FAIL() << "no exception";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "max_tokens must be a number");
    }
}
