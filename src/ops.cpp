#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "thread_pool.h"

namespace engine {

namespace {
std::unique_ptr<ThreadPool> g_pool;  // null means single-threaded
}  // namespace

void set_num_threads(size_t n) {
    g_pool.reset();
    if (n > 1) g_pool = std::make_unique<ThreadPool>(n);
}

size_t num_threads() { return g_pool ? g_pool->size() : 1; }

void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn) {
    if (g_pool) g_pool->parallel_for(n, fn);
    else fn(0, n);
}

// REVIEW(simd): SIMD = "single instruction, multiple data". A NEON register
// holds 4 floats, and vfmaq_f32 multiplies 4 pairs and adds them to 4 running
// sums in ONE instruction. Four independent accumulators (16 floats per
// iteration) also let the CPU overlap instructions instead of waiting for
// each add to finish before the next can start. The compiler will not do this
// by itself: it changes the order of the additions, so the result differs in
// the last bits, and C++ forbids that without permission (-ffast-math).
// That is fine here: the result is still well within the reference tolerance.
float dot(const float* a, const float* b, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += a[i] * b[i];  // leftover elements (and the non-ARM path)
    return sum;
}

// REVIEW(linear): A linear layer is one dot product per output number: output
// j of a token is the dot product of that token's vector with row j of W.
// Cost is rows * out_features * in_features multiply-adds, and that product is
// the whole model's running time. This version is the simplest correct one.
// Later optimizations (threads, SIMD, GPU) all target this loop.
//
// REVIEW(parallel-linear): The work is split by OUTPUT feature: each thread
// owns a range of j and computes those outputs for every row. Threads never
// write the same memory, so no locks are needed inside the loop, and each
// thread reads only its own slice of W. Splitting by row (token) instead
// would give nothing to parallelize during decode, where there is one row.
namespace {

// Weight loaders for the tiled kernel: 4 consecutive weights as float32.
inline float to_f32(float v) { return v; }
inline float to_f32(uint16_t v) { return half_to_float(v); }
#if defined(__ARM_NEON)
inline float32x4_t load4(const float* p) { return vld1q_f32(p); }
inline float32x4_t load4(const uint16_t* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
#endif

// REVIEW(register-blocking): Computes an R x C tile of outputs at once:
// y[r][c] = dot(x row r, W row c) for R tokens and C output features. Each
// loaded token vector is used C times and each weight vector R times, so a
// 2 x 2 tile needs half the loads per multiply-add of one dot product at a
// time. Loads, not arithmetic, were the limit for prefill.
//
// REVIEW(same-order): Every output is summed in EXACTLY the order dot() uses:
// four accumulators over steps of 16 inputs, then a 4-wide tail into the
// first, then a fixed horizontal add, then the leftover inputs. So a token's
// results are bit-identical whether computed alone (decode), in a tile
// (prefill), or at a chunk edge with any thread count. (Decode needs those
// four independent chains through ONE weight row: tiles that read several
// rows side by side, or a single chain, measured slower, see
// docs/cpu-performance.md.)
template <typename WT, int R, int C>
void tile(const float* const* xr, const WT* const* wr, size_t n, float* const* yr, size_t j) {
    size_t k = 0;
    float sum[R][C];
#if defined(__ARM_NEON)
    float32x4_t acc[R][C][4];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            for (int a = 0; a < 4; ++a) acc[r][c][a] = vdupq_n_f32(0.0f);
    for (; k + 16 <= n; k += 16) {
        for (int a = 0; a < 4; ++a) {
            const size_t off = k + 4 * static_cast<size_t>(a);
            float32x4_t xv[R], wv[C];
            for (int r = 0; r < R; ++r) xv[r] = vld1q_f32(xr[r] + off);
            for (int c = 0; c < C; ++c) wv[c] = load4(wr[c] + off);
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) acc[r][c][a] = vfmaq_f32(acc[r][c][a], xv[r], wv[c]);
        }
    }
    for (; k + 4 <= n; k += 4)
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
                acc[r][c][0] = vfmaq_f32(acc[r][c][0], vld1q_f32(xr[r] + k), load4(wr[c] + k));
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            sum[r][c] = vaddvq_f32(vaddq_f32(vaddq_f32(acc[r][c][0], acc[r][c][1]),
                                             vaddq_f32(acc[r][c][2], acc[r][c][3])));
#else
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) sum[r][c] = 0.0f;
#endif
    for (; k < n; ++k)
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) sum[r][c] += xr[r][k] * to_f32(wr[c][k]);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) yr[r][j + static_cast<size_t>(c)] = sum[r][c];
}

template <typename WT, int R>
void tile_rows(const float* const* xr, const WT* const* wr, int cols, size_t n, float* const* yr,
               size_t j) {
    if (cols == 2) tile<WT, R, 2>(xr, wr, n, yr, j);
    else tile<WT, R, 1>(xr, wr, n, yr, j);
}

// Outputs [j_begin, j_end) for every row of x, in 2 x 2 tiles. Loop order: a
// 2-feature slice of W stays in the fastest cache while all tokens pass over
// it. With one token (decode) this is one dot product per output, as before.
template <typename WT>
void linear_range(const Matrix& x, const WT* W, Matrix& y, size_t j_begin, size_t j_end) {
    constexpr size_t TR = 2, TC = 2;
    const size_t n = x.cols;
    for (size_t j = j_begin; j < j_end; j += TC) {
        const int cols = static_cast<int>(std::min(TC, j_end - j));
        const WT* wr[TC];
        for (size_t c = 0; c < TC; ++c)
            wr[c] = W + (j + (static_cast<int>(c) < cols ? c : 0)) * n;
        for (size_t r = 0; r < x.rows; r += TR) {
            const int rows = static_cast<int>(std::min(TR, x.rows - r));
            const float* xr[TR];
            float* yr[TR];
            for (size_t i = 0; i < TR; ++i) {
                const size_t row = r + (static_cast<int>(i) < rows ? i : 0);
                xr[i] = x.row(row);
                yr[i] = y.row(row);
            }
            if (rows == 2) tile_rows<WT, 2>(xr, wr, cols, n, yr, j);
            else tile_rows<WT, 1>(xr, wr, cols, n, yr, j);
        }
    }
}

}  // namespace

template <typename WB>
void linear_q8_range(const BlockQ8_0* xq, size_t rows, size_t nb, const WB* W, Matrix& y,
                     size_t j_begin, size_t j_end);

Matrix linear(const Matrix& x, WeightRef W, size_t out_features) {
    Matrix y(x.rows, out_features);
    if (W.dtype == DType::Q8_0 || W.dtype == DType::Q4_0) {
        // REVIEW(activation-quantization): With 8-bit weights the input rows
        // are quantized to Q8_0 too (once per call), so each block's dot
        // product is 32 multiplies of 8-bit integers, summed exactly in
        // 32-bit integers, then scaled once by d_x * d_w. This is what
        // llama.cpp does for Q8_0. It adds a second, small rounding error
        // (the input's), which the PyTorch reference reproduces.
        if (x.cols % kQ8Block != 0) throw std::runtime_error("linear: Q8_0/Q4_0 need a multiple of 32 inputs");
        const size_t nb = x.cols / kQ8Block;
        std::vector<BlockQ8_0> xq(x.rows * nb);
        parallel_for(x.rows, [&](size_t r_begin, size_t r_end) {
            for (size_t r = r_begin; r < r_end; ++r) quantize_row_q8_0(x.row(r), x.cols, &xq[r * nb]);
        });
        auto work = [&](size_t j_begin, size_t j_end) {
            if (W.dtype == DType::Q4_0) linear_q8_range(xq.data(), x.rows, nb, W.q4_0(), y, j_begin, j_end);
            else linear_q8_range(xq.data(), x.rows, nb, W.q8_0(), y, j_begin, j_end);
        };
        if (g_pool) g_pool->parallel_for(out_features, work);
        else work(0, out_features);
        return y;
    }
    auto work = [&](size_t j_begin, size_t j_end) {
        if (W.dtype == DType::F16) linear_range(x, W.f16(), y, j_begin, j_end);
        else linear_range(x, W.f32(), y, j_begin, j_end);
    };
    if (g_pool) g_pool->parallel_for(out_features, work);
    else work(0, out_features);
    return y;
}

void weight_row(WeightRef W, size_t row, size_t n, float* out) {
    if (W.dtype == DType::Q4_0) {
        const BlockQ4_0* src = W.q4_0() + row * (n / kQ8Block);
        for (size_t i = 0; i < n; ++i) {
            const BlockQ4_0& b = src[i / kQ8Block];
            const size_t k = i % kQ8Block;
            const int v = k < 16 ? (b.qs[k] & 0x0F) : (b.qs[k - 16] >> 4);
            out[i] = half_to_float(b.d) * static_cast<float>(v - 8);
        }
    } else if (W.dtype == DType::Q8_0) {
        const BlockQ8_0* src = W.q8_0() + row * (n / kQ8Block);
        for (size_t i = 0; i < n; ++i) {
            const BlockQ8_0& b = src[i / kQ8Block];
            out[i] = half_to_float(b.d) * static_cast<float>(b.qs[i % kQ8Block]);
        }
    } else if (W.dtype == DType::F16) {
        const uint16_t* src = W.f16() + row * n;
        for (size_t i = 0; i < n; ++i) out[i] = half_to_float(src[i]);
    } else {
        const float* src = W.f32() + row * n;
        for (size_t i = 0; i < n; ++i) out[i] = src[i];
    }
}

// REVIEW(half-conversion): A half has 1 sign, 5 exponent (bias 15) and 10
// mantissa bits; a float has 1, 8 (bias 127) and 23. Normal numbers: keep the
// sign, re-bias the exponent, shift the mantissa left by 13. Two special
// cases: exponent 0 means zero or a "subnormal" (no implicit leading 1, so it
// must be normalized), and exponent 31 means infinity or NaN.
float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);            // inf or NaN
    } else if (exp != 0) {
        bits = sign | ((exp + 112) << 23) | (mant << 13);     // normal: 127 - 15 = 112
    } else if (mant == 0) {
        bits = sign;                                          // +-0
    } else {                                                  // subnormal: normalize
        exp = 113;
        while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
        bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u)                                   // inf or NaN
        return sign | 0x7C00u | (abs > 0x7F800000u ? 0x200u : 0u);
    if (abs >= 0x477FF000u) return sign | 0x7C00u;            // rounds above 65504: inf
    if (abs < 0x38800000u) {                                  // below the smallest normal half
        if (abs < 0x33000000u) return sign;                   // rounds to zero
        const uint32_t e = abs >> 23;
        const uint32_t m = (abs & 0x7FFFFFu) | 0x800000u;
        // Subnormal half = round(f / 2^-24). With f = m * 2^(e - 150) (m has
        // its implicit leading 1), that is m >> (126 - e), rounded to even.
        const uint32_t shift = 126 - e;
        const uint32_t half = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1);
        const uint32_t mid = 1u << (shift - 1);
        return sign | static_cast<uint16_t>(half + (rest > mid || (rest == mid && (half & 1))));
    }
    const uint32_t rebiased = abs - (112u << 23);             // exponent from bias 127 to 15
    const uint32_t half = rebiased >> 13;
    const uint32_t rest = rebiased & 0x1FFFu;
    return sign | static_cast<uint16_t>(half + (rest > 0x1000u || (rest == 0x1000u && (half & 1))));
}

// REVIEW(f16-dot): Same as dot(), but b is float16. NEON loads 8 halves
// (16 bytes) and converts them to two vectors of 4 floats with vcvt_f32_f16,
// a single instruction each; the multiply-adds are float32. Reading half the
// bytes is the point: decode speed is set by memory traffic, not arithmetic.
float dot_f16(const float* a, const uint16_t* b, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (; i + 16 <= n; i += 16) {
        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(b + i));
        const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(b + i + 8));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(h0)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(h0));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vcvt_f32_f16(vget_low_f16(h1)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vcvt_high_f32_f16(h1));
    }
    // Same 4-wide tail as dot(), so both add in the same order: on the same
    // values the two functions give bit-identical results.
    for (; i + 4 <= n; i += 4)
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i))));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += a[i] * half_to_float(b[i]);
    return sum;
}

Matrix rmsnorm(const Matrix& x, const float* weight, float eps) {
    Matrix y(x.rows, x.cols);
    for (size_t r = 0; r < x.rows; ++r) {
        const float* in = x.row(r);
        float* out = y.row(r);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < x.cols; ++i) sum_sq += in[i] * in[i];
        const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(x.cols) + eps);
        for (size_t i = 0; i < x.cols; ++i) out[i] = in[i] * scale * weight[i];
    }
    return y;
}

// REVIEW(softmax): Subtracting the maximum first does not change the result
// (it cancels in the ratio) but keeps exp() from overflowing to infinity when
// a score is large.
void softmax(float* x, size_t n) {
    float max = x[0];
    for (size_t i = 1; i < n; ++i) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    for (size_t i = 0; i < n; ++i) x[i] /= sum;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// REVIEW(rope): The model has no other source of word order. RoPE pairs up
// element i with element i + head_dim/2 and rotates each pair by an angle of
// pos * inv_freq[i]. Low i rotates fast, high i slowly, like clock hands.
// Because both the query and the key are rotated, their dot product ends up
// depending on the DIFFERENCE of their positions, which is what attention
// needs: "how far back is this token?"
void apply_rope(float* vec, size_t head_dim, size_t pos, const float* inv_freq) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * inv_freq[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float a = vec[i];
        const float b = vec[i + half];
        vec[i] = a * c - b * s;
        vec[i + half] = b * c + a * s;
    }
}

namespace {
// Hardware half -> float where available (same result as half_to_float,
// which the Half tests check on all 65,536 values), else the software one.
inline float scale_of(uint16_t h) {
#if defined(__ARM_NEON)
    __fp16 v;
    std::memcpy(&v, &h, sizeof v);
    return static_cast<float>(v);
#else
    return half_to_float(h);
#endif
}
}  // namespace

void quantize_row_q8_0(const float* x, size_t n, BlockQ8_0* out) {
    for (size_t b = 0; b < n / kQ8Block; ++b) {
        const float* v = x + b * kQ8Block;
        float amax = 0.0f;
        for (size_t i = 0; i < kQ8Block; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        out[b].d = float_to_half(d);
        for (size_t i = 0; i < kQ8Block; ++i)
            out[b].qs[i] = static_cast<int8_t>(std::round(v[i] * id));  // halves away from zero
    }
}

namespace {

// REVIEW(int8-dot): vdotq_s32 multiplies 16 pairs of 8-bit integers and adds
// each group of 4 products into one of 4 32-bit lanes: 16 multiply-adds in
// one instruction, four times as many as a float32 FMA does. Integer sums are
// exact, so the only rounding is in the per-block float scaling.
//
// REVIEW(q8-order): The fixed order every Q8_0 output is summed in, by every
// kernel (decode, prefill tiles, the scalar fallback):
//   t_b = exact integer dot product of block b (any order: integers are exact)
//   acc[b % 4] = acc[b % 4] + float(t_b) * (d_x * d_w)   (multiply, then add)
//   result = (acc[0] + acc[1]) + (acc[2] + acc[3])
// Because the order depends only on the block number, a token gets
// bit-identical results in decode and in prefill. (This order, with the four
// blocks' totals in one vector, also measured faster than per-lane sums.)

// Weight value k (-127..127 or -8..7) of a block, for the scalar code.
inline int32_t wq(const BlockQ8_0& b, size_t k) { return b.qs[k]; }
inline int32_t wq(const BlockQ4_0& b, size_t k) {
    return (k < 16 ? (b.qs[k] & 0x0F) : (b.qs[k - 16] >> 4)) - 8;
}

template <typename WB>
int32_t block_isum(const BlockQ8_0& a, const WB& b) {
    int32_t s = 0;
    for (size_t k = 0; k < kQ8Block; ++k) s += static_cast<int32_t>(a.qs[k]) * wq(b, k);
    return s;
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
// A weight block's 32 values as two vectors of 16 int8 (values 0-15, 16-31).
inline void load_w(const BlockQ8_0& b, int8x16_t& lo, int8x16_t& hi) {
    lo = vld1q_s8(b.qs);
    hi = vld1q_s8(b.qs + 16);
}
// REVIEW(nibble-unpack): Low 4 bits of each byte = values 0-15, high 4 bits
// = values 16-31. Mask, shift, then subtract 8: 16 weights per instruction.
inline void load_w(const BlockQ4_0& b, int8x16_t& lo, int8x16_t& hi) {
    const uint8x16_t v = vld1q_u8(b.qs);
    const int8x16_t eight = vdupq_n_s8(8);
    lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), eight);
    hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
}
#endif

// Leftover blocks [i, nb) in scalar code, then the final fixed-order add.
// Separate statements: the compiler may not fuse the multiply and the add.
template <typename WB, int R, int C>
void q8_finish(float (&acc)[R][C][4], size_t i, const BlockQ8_0* const* xr,
               const WB* const* wr, size_t nb, float* const* yr, size_t j) {
    for (; i < nb; ++i)
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const float scale = scale_of(xr[r][i].d) * scale_of(wr[c][i].d);
                const float term = static_cast<float>(block_isum(xr[r][i], wr[c][i])) * scale;
                acc[r][c][i % 4] = acc[r][c][i % 4] + term;
            }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            const float lo = acc[r][c][0] + acc[r][c][1];
            const float hi = acc[r][c][2] + acc[r][c][3];
            yr[r][j + static_cast<size_t>(c)] = lo + hi;
        }
}

// R x C tile with vdotq_s32. Four blocks at a time: the four blocks' integer
// totals land in one vector (lane m = block i + m), so one multiply-add
// updates all four accumulators.
template <typename WB, int R, int C>
void q8_tile(const BlockQ8_0* const* xr, const WB* const* wr, size_t nb, float* const* yr,
             size_t j) {
    float acc[R][C][4] = {};
    size_t i = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t A[R][C];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) A[r][c] = vdupq_n_f32(0.0f);
    for (; i + 4 <= nb; i += 4) {
        float32x4_t dx[R], dw[C];
        for (int r = 0; r < R; ++r) {
            const BlockQ8_0* b = xr[r] + i;
            const float v[4] = {scale_of(b[0].d), scale_of(b[1].d), scale_of(b[2].d), scale_of(b[3].d)};
            dx[r] = vld1q_f32(v);
        }
        for (int c = 0; c < C; ++c) {
            const WB* b = wr[c] + i;
            const float v[4] = {scale_of(b[0].d), scale_of(b[1].d), scale_of(b[2].d), scale_of(b[3].d)};
            dw[c] = vld1q_f32(v);
        }
        // REVIEW(load-once): Each block is loaded (and, for Q4_0, unpacked)
        // once and used by the whole tile: the inputs' blocks by every
        // column, the weights' blocks by every row. Integer totals and float
        // steps are unchanged, so results stay bit-identical.
        int32x4_t q[R][C];  // pairwise sums of blocks 0+1, later 2+3
        for (int half = 0; half < 2; ++half) {
            int32x4_t p[R][C][2];
            for (int m = 0; m < 2; ++m) {
                const size_t b = i + static_cast<size_t>(2 * half + m);
                int8x16_t xl[R], xh[R], wl[C], wh[C];
                for (int r = 0; r < R; ++r) {
                    xl[r] = vld1q_s8(xr[r][b].qs);
                    xh[r] = vld1q_s8(xr[r][b].qs + 16);
                }
                for (int c = 0; c < C; ++c) load_w(wr[c][b], wl[c], wh[c]);
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < C; ++c)
                        p[r][c][m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), xl[r], wl[c]), xh[r], wh[c]);
            }
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) {
                    const int32x4_t pair = vpaddq_s32(p[r][c][0], p[r][c][1]);
                    if (half == 0) {
                        q[r][c] = pair;
                    } else {
                        const int32x4_t t = vpaddq_s32(q[r][c], pair);
                        A[r][c] = vmlaq_f32(A[r][c], vcvtq_f32_s32(t), vmulq_f32(dx[r], dw[c]));
                    }
                }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) vst1q_f32(acc[r][c], A[r][c]);
#endif
    q8_finish<WB, R, C>(acc, i, xr, wr, nb, yr, j);
}

}  // namespace

float dot_q8_0(const BlockQ8_0* a, const BlockQ8_0* b, size_t n_blocks) {
    float result = 0.0f;
    float* out[1] = {&result};
    q8_tile<BlockQ8_0, 1, 1>(&a, &b, n_blocks, out, 0);
    return result;
}

float dot_q4_0(const BlockQ8_0* x, const BlockQ4_0* w, size_t n_blocks) {
    float result = 0.0f;
    float* out[1] = {&result};
    q8_tile<BlockQ4_0, 1, 1>(&x, &w, n_blocks, out, 0);
    return result;
}

void quantize_row_q4_0(const float* x, size_t n, BlockQ4_0* out) {
    for (size_t b = 0; b < n / kQ8Block; ++b) {
        const float* v = x + b * kQ8Block;
        float amax = 0.0f, max = 0.0f;
        for (size_t i = 0; i < kQ8Block; ++i)
            if (std::fabs(v[i]) > amax) {
                amax = std::fabs(v[i]);
                max = v[i];
            }
        const float d = max / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        out[b].d = float_to_half(d);
        for (size_t j = 0; j < kQ8Block / 2; ++j) {
            const int lo = std::min(15, static_cast<int>(static_cast<int8_t>(v[j] * id + 8.5f)));
            const int hi = std::min(15, static_cast<int>(static_cast<int8_t>(v[j + 16] * id + 8.5f)));
            out[b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

template <typename WB>
void linear_q8_range(const BlockQ8_0* xq, size_t rows, size_t nb, const WB* W, Matrix& y,
                     size_t j_begin, size_t j_end) {
    // REVIEW(register-blocking): 4x4 tiles for quantized prefill: each
    // input block is used by 4 weight rows and each weight block (unpacked
    // once, for Q4_0) by 4 input rows. Each output keeps its own
    // accumulators, so the tile shape does not change any result. Measured
    // against 2x2 on 1.7B: Q8_0 about +5%, Q4_0 +11-20%.
    constexpr size_t TR = 4, TC = 4;
    auto one = [&](size_t row, size_t col) {
        const BlockQ8_0* xr[1] = {xq + row * nb};
        const WB* wr[1] = {W + col * nb};
        float* yr[1] = {y.row(row)};
        q8_tile<WB, 1, 1>(xr, wr, nb, yr, col);
    };
    if (rows == 1) {  // decode: one weight row at a time
        for (size_t j = j_begin; j < j_end; ++j) one(0, j);
        return;
    }
    size_t j = j_begin;
    for (; j + TC <= j_end; j += TC) {
        const WB* wr[TC];
        for (size_t c = 0; c < TC; ++c) wr[c] = W + (j + c) * nb;
        size_t r = 0;
        for (; r + TR <= rows; r += TR) {
            const BlockQ8_0* xr[TR];
            float* yr[TR];
            for (size_t i = 0; i < TR; ++i) {
                xr[i] = xq + (r + i) * nb;
                yr[i] = y.row(r + i);
            }
            q8_tile<WB, TR, TC>(xr, wr, nb, yr, j);
        }
        for (; r < rows; ++r) {  // leftover rows: one row against the tile's columns
            const BlockQ8_0* xr[1] = {xq + r * nb};
            float* yr[1] = {y.row(r)};
            q8_tile<WB, 1, TC>(xr, wr, nb, yr, j);
        }
    }
    for (; j < j_end; ++j)  // leftover columns
        for (size_t r = 0; r < rows; ++r) one(r, j);
}

// Both weight formats are used from linear(), above this point.
template void linear_q8_range<BlockQ8_0>(const BlockQ8_0*, size_t, size_t, const BlockQ8_0*,
                                         Matrix&, size_t, size_t);
template void linear_q8_range<BlockQ4_0>(const BlockQ8_0*, size_t, size_t, const BlockQ4_0*,
                                         Matrix&, size_t, size_t);

}  // namespace engine
