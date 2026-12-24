// The CUDA backend's only entry point. Plain C++, so files compiled without
// the CUDA compiler can include it.
#pragma once

#include <memory>

#include "../backend.h"

namespace engine {

// Runs on GPU 0. Throws std::runtime_error if there is no usable GPU.
std::shared_ptr<Backend> make_cuda_backend();

}  // namespace engine
