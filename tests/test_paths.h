// Where the tests find their data. ENGINE_SOURCE_DIR is set by CMakeLists.txt,
// so the tests work no matter which folder they are run from.
#pragma once

#include <string>

namespace engine::test {

inline std::string source_path(const std::string& relative) {
    return std::string(ENGINE_SOURCE_DIR) + "/" + relative;
}

inline const std::string kTinyModel = source_path("tests/fixtures/tiny/model.bin");
inline const std::string kTinyReference = source_path("tests/fixtures/tiny/reference.bin");
inline const std::string kTokenizer = source_path("tests/fixtures/smollm2-tokenizer/tokenizer.bin");
inline const std::string kTokenizerCases = source_path("tests/fixtures/smollm2-tokenizer/cases.tsv");

}  // namespace engine::test
