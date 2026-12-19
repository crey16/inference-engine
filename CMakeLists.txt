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
  src/model.cpp
  src/verify.cpp)
target_include_directories(engine_core PUBLIC src)
target_compile_options(engine_core PUBLIC -Wall -Wextra -Wpedantic)

add_executable(engine src/main.cpp)
target_link_libraries(engine PRIVATE engine_core)
