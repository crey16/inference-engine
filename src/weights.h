// Reads the files written by tools/export_weights.py (see docs/weight-format.md).
//
// The file is memory-mapped, not copied: each TensorView points straight into
// the mapped file. Loading a multi-gigabyte model is therefore near-instant,
// and the OS pages weights in from disk only when they are first touched.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine {

// REVIEW(file-format): This struct is read with a single memcpy from the file,
// so its fields, their order and their sizes must match pack_config() in
// tools/export_weights.py exactly. Every field is 4 bytes, so the compiler
// inserts no padding. The static_assert below guards the total size.
struct ModelConfig {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t intermediate_size;
    uint32_t max_position_embeddings;
    float rms_norm_eps;
    float rope_theta;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t tie_word_embeddings;
};
static_assert(sizeof(ModelConfig) == 48, "ModelConfig must match the exporter");

// REVIEW(float16): F16 is IEEE half precision: 1 sign bit, 5 exponent bits,
// 10 mantissa bits (about 3 decimal digits, largest value 65,504). Weights
// stored this way take half the bytes of float32, and decode speed is limited
// by how many bytes are read per token. All arithmetic still happens in
// float32: values are converted as they are loaded.
//
// REVIEW(q8_0): Q8_0 is an 8-bit format (the same layout as llama.cpp's
// Q8_0): each run of 32 weights in a row is stored as 32 signed 8-bit
// integers plus one float16 scale d, and weight i is d * q[i]. That is 34
// bytes per 32 weights, about 1.06 bytes per weight instead of 4 (float32)
// or 2 (float16). The scale is chosen per block as max|w| / 127, so a block
// with small weights keeps its precision even if another block is large.
//
// REVIEW(q4_0): Q4_0 (also llama.cpp's layout) stores each block of 32
// weights as a float16 scale d plus 32 four-bit values packed two per byte:
// byte j holds value j in its low 4 bits and value j + 16 in its high 4 bits.
// A stored v (0..15) means d * (v - 8). 18 bytes per 32 weights = 4.5 bits.
// The scale is chosen so the largest-magnitude weight maps exactly to -8.
enum class DType : uint32_t { F32 = 0, I32 = 1, F16 = 2, Q8_0 = 3, Q4_0 = 4 };

constexpr size_t kQ8Block = 32;  // weights per Q8_0 block
struct BlockQ8_0 {
    uint16_t d;              // scale, float16 bits
    int8_t qs[kQ8Block];     // the 32 quantized values
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes, as in the file");
struct BlockQ4_0 {
    uint16_t d;                // scale, float16 bits
    uint8_t qs[kQ8Block / 2];  // 32 four-bit values, see above
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes, as in the file");

// Bytes a tensor of this dtype and shape takes in the file. Throws if the
// shape is impossible for the dtype (Q8_0 needs rows that are a multiple of 32).
uint64_t tensor_bytes(DType t, const std::vector<uint64_t>& shape);

// A non-owning view of one tensor inside the mapped file. It is only valid
// while the WeightFile it came from is alive.
struct TensorView {
    DType dtype;
    std::vector<uint64_t> shape;
    const void* data;   // points into the mapping
    uint64_t nbytes;

    uint64_t num_elements() const;
    const float* f32() const;      // throws if dtype is not F32
    const int32_t* i32() const;    // throws if dtype is not I32
    const uint16_t* f16() const;   // throws if dtype is not F16 (raw half-precision bits)
    const BlockQ8_0* q8_0() const; // throws if dtype is not Q8_0
    const BlockQ4_0* q4_0() const; // throws if dtype is not Q4_0
};

class WeightFile {
public:
    explicit WeightFile(const std::string& path);
    ~WeightFile();

    // REVIEW(ownership): This object owns an OS resource (the mapping). If it
    // could be copied, two objects would unmap the same memory. Copying is
    // therefore deleted. This is the "rule of five" in practice.
    WeightFile(const WeightFile&) = delete;
    WeightFile& operator=(const WeightFile&) = delete;

    bool has_config() const { return has_config_; }
    const ModelConfig& config() const;                 // throws if absent
    bool contains(const std::string& name) const;
    const TensorView& get(const std::string& name) const;  // throws if absent
    const std::vector<std::string>& names() const { return names_; }  // file order

private:
    void* map_ = nullptr;
    size_t map_size_ = 0;
    bool has_config_ = false;
    ModelConfig config_{};
    std::vector<std::string> names_;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace engine
