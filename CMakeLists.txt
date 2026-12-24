cmake_minimum_required(VERSION 3.16)
project(inference_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # lets VS Code understand the project

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(engine_core
  src/weights.cpp
  src/ops.cpp
  src/backend.cpp
  src/model.cpp
  src/verify.cpp
  src/unicode.cpp
  src/tokenizer.cpp
  src/sampler.cpp
  src/thread_pool.cpp
  src/engine.cpp
    src/scheduler.cpp
    src/json.cpp
    src/http.cpp
    src/server.cpp
  src/constraint.cpp
  src/chat.cpp)
target_include_directories(engine_core PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(engine_core PUBLIC Threads::Threads)
target_compile_options(engine_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

# REVIEW(cuda-build): Off by default, so the project builds on machines without
# an NVIDIA GPU (the Mac). When on, .cu files go through nvcc, which splits
# each into GPU code and ordinary C++. "86" is the RTX 3070's compute
# capability: nvcc generates machine code for exactly that generation.
option(ENGINE_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)
if(ENGINE_CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  find_package(CUDAToolkit REQUIRED)
  target_sources(engine_core PRIVATE src/cuda/cuda_backend.cpp src/cuda/kernels.cu)
  target_compile_definitions(engine_core PRIVATE ENGINE_CUDA)
  target_link_libraries(engine_core PRIVATE CUDA::cudart)
endif()

add_executable(engine src/main.cpp)
target_link_libraries(engine PRIVATE engine_core)

# ---------------------------------------------------------------------------
# Tests (GoogleTest). Turn off with -DENGINE_BUILD_TESTS=OFF.
# Run: ctest --test-dir build              (everything)
#      ctest --test-dir build -LE slow     (skip the real-model test)
# ---------------------------------------------------------------------------
option(ENGINE_BUILD_TESTS "Build the unit and integration tests" ON)

if(ENGINE_BUILD_TESTS)
  # REVIEW(fetchcontent): CMake downloads GoogleTest at configure time and
  # builds it as part of this project. Pinning a release (and its hash) means
  # everyone gets the same version, with nothing to install by hand.
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  include(GoogleTest)

  # Fast tests: math ops, weight loading, and the tiny fixture end to end.
  add_executable(engine_tests
    tests/ops_test.cpp
    tests/weights_test.cpp
    tests/model_test.cpp
    tests/unicode_test.cpp
    tests/tokenizer_test.cpp
    tests/sampler_test.cpp
    tests/thread_pool_test.cpp
    tests/engine_test.cpp
    tests/constraint_test.cpp
    tests/chat_test.cpp
    tests/f16_test.cpp
    tests/q8_test.cpp
    tests/batch_test.cpp
    tests/json_test.cpp
    tests/server_test.cpp)
  if(ENGINE_CUDA)
    target_sources(engine_tests PRIVATE tests/cuda_test.cpp)
  endif()
  target_link_libraries(engine_tests PRIVATE engine_core GTest::gtest_main)
  target_compile_definitions(engine_tests PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  gtest_discover_tests(engine_tests)
  if(ENGINE_CUDA)  # the suites that do not depend on the device, again on the GPU
    gtest_discover_tests(engine_tests TEST_PREFIX "gpu/" TEST_LIST gpu_tests
      TEST_FILTER "EngineApi.*:ConstrainedEngine.*:GenerateBatch.*:SchedulerTest.*:PrefixCacheTest.*:ServerE2E.*"
      PROPERTIES ENVIRONMENT "ENGINE_TEST_DEVICE=cuda")
  endif()

  # Slow test: the real SmolLM2-135M (skips itself if models/ is absent).
  add_executable(engine_real_model_test tests/real_model_test.cpp)
  target_link_libraries(engine_real_model_test PRIVATE engine_core GTest::gtest_main)
  target_compile_definitions(engine_real_model_test PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  gtest_discover_tests(engine_real_model_test PROPERTIES LABELS slow)
  if(ENGINE_CUDA)
    gtest_discover_tests(engine_real_model_test TEST_PREFIX "gpu/" TEST_LIST gpu_real_model_tests
      PROPERTIES LABELS slow ENVIRONMENT "ENGINE_TEST_DEVICE=cuda")
  endif()
endif()
