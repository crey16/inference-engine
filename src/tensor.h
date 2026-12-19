// The engine's only tensor type: a 2-D array of floats, stored row by row.
#pragma once

#include <cstddef>
#include <vector>

namespace engine {

// REVIEW(tensor): "Row-major" means element (r, c) lives at data[r * cols + c].
// A row is therefore a contiguous run of `cols` floats, and row(r) is just a
// pointer to its first element. Every loop in ops.cpp relies on this layout.
// In the forward pass, rows are token positions and columns are features.
struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<float> data;

    Matrix() = default;
    Matrix(size_t r, size_t c) : rows(r), cols(c), data(r * c, 0.0f) {}

    float* row(size_t r) { return data.data() + r * cols; }
    const float* row(size_t r) const { return data.data() + r * cols; }
};

}  // namespace engine
