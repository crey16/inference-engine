// Where the tests find their data, and which device they run on. ENGINE_SOURCE_DIR is set by CMakeLists.txt,
// so the tests work no matter which folder they are run from.
#pragma once

#include <cstdlib>
#include <memory>
#include <string>

#include "backend.h"

namespace engine::test {

inline std::string source_path(const std::string& relative) {
    return std::string(ENGINE_SOURCE_DIR) + "/" + relative;
}

inline const std::string kTinyModel = source_path("tests/fixtures/tiny/model.bin");
inline const std::string kTinyReference = source_path("tests/fixtures/tiny/reference.bin");
inline const std::string kTokenizer = source_path("tests/fixtures/smollm2-tokenizer/tokenizer.bin");
inline const std::string kTokenizerCases = source_path("tests/fixtures/smollm2-tokenizer/cases.tsv");

// The device for tests that apply to every backend: the CPU, or what the
// environment variable ENGINE_TEST_DEVICE says. ctest runs those tests twice in
// a CUDA build (the second time as "gpu/...").
inline bool on_gpu() {
    const char* d = std::getenv("ENGINE_TEST_DEVICE");
    return d && std::string(d) == "cuda";
}
inline std::shared_ptr<Backend> backend() {
    static const std::shared_ptr<Backend> b = make_backend(on_gpu() ? "cuda" : "cpu");
    return b;
}

}  // namespace engine::test
