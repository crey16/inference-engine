// The GPU kernels: the math of ops.h, written for thousands of threads.
// See docs/cuda.md.
//
// REVIEW(gpu-threads): A kernel is a function that very many threads run at
// once, each with its own index. Threads are grouped:
//   warp  = 32 threads that execute the same instruction together. One thread
//           of a warp is a "lane". This is the unit the hardware schedules.
//   block = some warps (here 8, so 256 threads) that run on one "streaming
//           multiprocessor" (SM) and can share fast memory and wait for each
//           other. The RTX 3070 has 46 SMs.
//   grid  = all blocks of one launch. Blocks run in any order and cannot wait
//           for each other, so each must be independent.
#include "kernels.h"

#include <cuda_fp16.h>
#include <mma.h>

#include <stdexcept>
#include <string>

namespace engine::cuda {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(err));
}

namespace {

constexpr int kWarp = 32;
constexpr int kBlock = 256;               // threads per block
constexpr int kWarps = kBlock / kWarp;

template <typename T>
__host__ __device__ constexpr T div_up(T a, T b) { return (a + b - 1) / b; }

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(uint16_t v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}

// ---------------------------------------------------------------------------
// Elementwise kernels: one thread per number.
//
// REVIEW(launch): `kernel<<<grid, block, shared bytes, stream>>>(args)` queues
// the kernel. The grid is rounded up to whole blocks, so the threads past the
// end must do nothing: that is the `if (i < n)` in every kernel.
// ---------------------------------------------------------------------------
template <typename WT>
__global__ void embed_kernel(const WT* W, const int32_t* ids, float* out, int cols, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_f32(W[static_cast<size_t>(ids[i / cols]) * cols + i % cols]);
}

__global__ void add_kernel(float* a, const float* b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void silu_mul_kernel(float* gate, const float* up, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

// ---------------------------------------------------------------------------
// Reductions: many numbers to one.
// ---------------------------------------------------------------------------
struct Sum { __device__ float operator()(float a, float b) const { return a + b; } };
struct Max { __device__ float operator()(float a, float b) const { return fmaxf(a, b); } };

// REVIEW(warp-reduction): Lanes of a warp can read each other's registers
// ("shuffle"). Each step adds the value from `s` lanes further on, for s = 16,
// 8, 4, 2, 1, so after 5 steps lane 0 holds the total of 32 values. A loop
// would take 31. Only lane 0's result is meaningful.
template <typename Op>
__device__ __forceinline__ float warp_reduce(float v, Op op) {
    for (int s = kWarp / 2; s > 0; s /= 2) v = op(v, __shfl_down_sync(0xffffffffu, v, s));
    return v;
}

// REVIEW(shared-memory): Shared memory is a small, fast memory (at most 48 KB
// per block by default) that all threads of a block see. Here each warp leaves
// its result there and the first warp combines them. __syncthreads() makes
// every thread wait until all have arrived: without it a thread could read a
// slot before its owner has written it. `scratch` needs one float per warp.
// Every thread gets the result.
template <int WARPS = kWarps, typename Op>
__device__ __forceinline__ float block_reduce(float v, float* scratch, Op op) {
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    v = warp_reduce(v, op);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float r = scratch[0];
        for (int w = 1; w < WARPS; ++w) r = op(r, scratch[w]);
        scratch[0] = r;
    }
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();  // so the caller may reuse scratch
    return result;
}

// One block per row.
__global__ void rmsnorm_kernel(const float* x, const float* weight, float* y, int cols, float eps) {
    __shared__ float scratch[kWarps];
    const float* in = x + static_cast<size_t>(blockIdx.x) * cols;
    float* out = y + static_cast<size_t>(blockIdx.x) * cols;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += kBlock) sum += in[i] * in[i];
    sum = block_reduce(sum, scratch, Sum{});
    const float scale = 1.0f / sqrtf(sum / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += kBlock) out[i] = in[i] * scale * weight[i];
}

// ---------------------------------------------------------------------------
// Matrix multiply, for a few tokens at a time (decode).
//
// REVIEW(coalescing): One warp computes one output: the dot product of a row
// of W with each of R token vectors. The 32 lanes read 4 consecutive weights
// each, so the warp reads 128 consecutive weights with one instruction, which
// the hardware turns into a few full-width memory transfers. If each lane read
// a different row instead, the same instruction would touch 32 separate places
// and waste most of every transfer. Decode speed is memory speed, so this
// layout is what matters most in this file.
//
// R > 1 serves several sequences at once: each weight is read once and used R
// times.
// ---------------------------------------------------------------------------
struct F4 { float v[4]; };
__device__ __forceinline__ F4 load4(const float* p) {
    const float4 f = *reinterpret_cast<const float4*>(p);
    return {{f.x, f.y, f.z, f.w}};
}
__device__ __forceinline__ F4 load4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return {{a.x, a.y, b.x, b.y}};
}

template <typename WT, int R>
__global__ void matvec_kernel(const float* x, const WT* W, float* y, int in, int out) {
    const int lane = threadIdx.x % kWarp;
    const int o = blockIdx.x * kWarps + threadIdx.x / kWarp;
    if (o >= out) return;
    const WT* w = W + static_cast<size_t>(o) * in;
    float acc[R] = {};
    if (in % 4 == 0) {
        for (int i = 4 * lane; i < in; i += 4 * kWarp) {
            const F4 a = load4(w + i);
            for (int r = 0; r < R; ++r) {
                const F4 b = load4(x + static_cast<size_t>(r) * in + i);
                for (int k = 0; k < 4; ++k) acc[r] += a.v[k] * b.v[k];
            }
        }
    } else {  // 4-wide loads need aligned rows; no real model takes this path
        for (int i = lane; i < in; i += kWarp)
            for (int r = 0; r < R; ++r) acc[r] += to_f32(w[i]) * x[static_cast<size_t>(r) * in + i];
    }
    for (int r = 0; r < R; ++r) {
        const float total = warp_reduce(acc[r], Sum{});
        if (lane == 0) y[static_cast<size_t>(r) * out + o] = total;
    }
}

// ---------------------------------------------------------------------------
// Matrix multiply for many tokens (prefill), on the tensor cores.
//
// REVIEW(tensor-cores): A tensor core is a circuit that multiplies two small
// matrices in one instruction: here a warp computes D += A * B on 16 x 16
// tiles, 4,096 multiply-adds. The inputs are float16, the sums float32. The
// 32 lanes hold each tile together (a "fragment", in an order the hardware
// chooses), so tiles are only loaded, multiplied and stored as a whole.
//
// REVIEW(split-float): Our token vectors are float32, and rounding them to
// float16 (11 significant bits) would cost accuracy that `engine verify`
// notices. So each value is split exactly like a price into dollars and cents:
//   hi = x rounded to float16,   lo = (x - hi) rounded to float16
// and x * w = hi * w + lo * w, two tensor-core multiplies. Together they carry
// about 22 bits. Before splitting, each row is multiplied by a power of two
// that brings its largest value near 2^14: float16 overflows at 65,504, and
// very small numbers lose digits. Powers of two scale without any rounding.
//
// REVIEW(tiled-matmul): A block computes 64 outputs for 64 tokens, 32 inputs at
// a time. The weights and inputs for one such stage go into shared memory once,
// and every warp uses them from there: warp w computes 16 outputs for all 64
// tokens. So each weight read from GPU memory is used 64 times, and arithmetic,
// not memory, is the limit.
// ---------------------------------------------------------------------------
constexpr int kTile = 16;         // tensor-core tile side
constexpr int kTokenTiles = 4;    // per block: 64 tokens
constexpr int kOutTiles = 4;      // per block: 64 outputs, one warp for each 16
constexpr int kStage = 32;        // inputs per stage
constexpr int kStageTiles = kStage / kTile;
constexpr int kStripStages = 8;   // stages per strip: 256 inputs
constexpr int kCoreBlock = kOutTiles * kWarp;  // threads

// REVIEW(packed-tiles): Where the split values go. In an ordinary row-major
// matrix the 16 rows of a tile are far apart, so loading one tile touches 16
// cache lines; the loads, not the multiplications, were the limit. Here each
// tile's 256 values are stored together (4 cache lines), its lo part right
// after its hi part. Returns the index of the hi value of (row, col).
__device__ __forceinline__ size_t packed_index(int row, int col, int cols) {
    const size_t tile = static_cast<size_t>(row / kTile) * (cols / kTile) + col / kTile;
    return tile * 2 * kTile * kTile + row % kTile * kTile + col % kTile;
}

// Splits row r of x (one block per row) into hi and lo, scaled by scales[r].
// Rows from `rows` on, which fill up the last tile, become zero.
__global__ void split_kernel(const float* x, __half* packed, float* scales, int rows, int cols) {
    __shared__ float scratch[kWarps];
    const int row = blockIdx.x;
    const float* in = x + static_cast<size_t>(row) * cols;
    const bool real = row < rows;
    float scale = 1.0f;
    if (real) {
        float m = 0.0f;
        for (int i = threadIdx.x; i < cols; i += kBlock) m = fmaxf(m, fabsf(in[i]));
        m = block_reduce(m, scratch, Max{});
        if (m > 0.0f && isfinite(m)) scale = exp2f(fminf(13.0f - floorf(log2f(m)), 120.0f));
        if (threadIdx.x == 0) scales[row] = scale;
    }
    for (int i = threadIdx.x; i < cols; i += kBlock) {
        const float scaled = real ? in[i] * scale : 0.0f;
        const __half hi = __float2half(scaled);
        const size_t at = packed_index(row, i, cols);
        packed[at] = hi;
        packed[at + kTile * kTile] = __float2half(scaled - __half2float(hi));
    }
}

// REVIEW(truncated-sums): The tensor core's running float32 sum is rounded
// toward zero, not to nearest: measured, long sums came out too small in
// nearly every case, by 10 times the usual rounding error. So a sum inside the
// tensor core only ever covers one 16-input step (`part`); the parts are added
// up by ordinary float32 additions, whose errors go both ways and mostly
// cancel. Adding in two levels (steps into a strip, strips into the total)
// keeps the chains short, which also limits the error.
//
// REVIEW(load-ahead): Copying a stage from GPU memory takes hundreds of cycles.
// Loading, waiting and then computing was slower than the version without
// shared memory. So the threads first ASK for the next stage (into registers,
// 12 numbers each), compute the current one while the reads are under way, and
// only then copy the registers to shared memory.
__global__ void tensor_core_kernel(const __half* packed, const __half* W, float* y,
                                   const float* scales, int rows, int in, int out) {
    namespace wmma = nvcuda::wmma;
    using Sums = wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>;
    using Tokens = wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, __half, wmma::row_major>;
    // W is [out, in] by rows; as the right-hand matrix we need its transpose,
    // which is the same memory read as column-major.
    using Weights = wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, __half, wmma::col_major>;
    __shared__ __align__(16) __half weights[kOutTiles * kTile][kStage];
    __shared__ __align__(16) __half tokens[kTokenTiles][kStageTiles][2][kTile * kTile];  // [..][hi, lo]
    const int id = threadIdx.x, lane = id % kWarp, warp = id / kWarp;
    const int row0 = blockIdx.y * kTokenTiles * kTile, out0 = blockIdx.x * kOutTiles * kTile;
    const int padded = div_up(rows, kTile) * kTile;

    // Everything is copied in pieces of 8 halves (int4 = 16 bytes).
    constexpr int kPiece = 8;
    constexpr int kWeightPieces = sizeof(weights) / sizeof(int4), kTokenPieces = sizeof(tokens) / sizeof(int4);
    static_assert(kWeightPieces % kCoreBlock == 0 && kTokenPieces % kCoreBlock == 0, "uneven shares");
    constexpr int kPerRow = kStage / kPiece, kPerTile = 2 * kTile * kTile / kPiece;
    constexpr int kMyWeights = div_up(kWeightPieces, kCoreBlock), kMyTokens = div_up(kTokenPieces, kCoreBlock);
    int4 next_w[kMyWeights], next_t[kMyTokens];
    const int4 zero = make_int4(0, 0, 0, 0);
    auto ask = [&](int k0) {
        for (int p = 0, i = id; p < kMyWeights; ++p, i += kCoreBlock) {
            const int o = out0 + i / kPerRow, k = k0 + i % kPerRow * kPiece;
            next_w[p] = o < out && k < in
                            ? *reinterpret_cast<const int4*>(W + static_cast<size_t>(o) * in + k) : zero;
        }
        for (int p = 0, i = id; p < kMyTokens; ++p, i += kCoreBlock) {
            const int tile = i / kPerTile;
            const int row = row0 + tile / kStageTiles * kTile, k = k0 + tile % kStageTiles * kTile;
            next_t[p] = row < padded && k < in
                            ? *reinterpret_cast<const int4*>(packed + packed_index(row, k, in) + i % kPerTile * kPiece)
                            : zero;
        }
    };
    auto store = [&] {
        for (int p = 0, i = id; p < kMyWeights; ++p, i += kCoreBlock)
            reinterpret_cast<int4*>(weights)[i] = next_w[p];
        for (int p = 0, i = id; p < kMyTokens; ++p, i += kCoreBlock)
            reinterpret_cast<int4*>(tokens)[i] = next_t[p];
    };

    Sums total[kTokenTiles], strip[kTokenTiles];
    for (int t = 0; t < kTokenTiles; ++t) {
        wmma::fill_fragment(total[t], 0.0f);
        wmma::fill_fragment(strip[t], 0.0f);
    }
    ask(0);
    for (int k0 = 0, stage = 1; k0 < in; k0 += kStage, ++stage) {
        __syncthreads();  // all warps are done with the previous stage
        store();
        __syncthreads();
        if (k0 + kStage < in) ask(k0 + kStage);
        for (int j = 0; j < kStageTiles; ++j) {
            Weights w;
            wmma::load_matrix_sync(w, &weights[warp * kTile][j * kTile], kStage);
            for (int t = 0; t < kTokenTiles; ++t) {
                Tokens a;
                Sums part;
                wmma::fill_fragment(part, 0.0f);
                wmma::load_matrix_sync(a, tokens[t][j][1], kTile);  // lo: the small terms first
                wmma::mma_sync(part, a, w, part);
                wmma::load_matrix_sync(a, tokens[t][j][0], kTile);  // hi
                wmma::mma_sync(part, a, w, part);
                for (int i = 0; i < part.num_elements; ++i) strip[t].x[i] += part.x[i];
            }
        }
        if (stage % kStripStages == 0 || k0 + kStage >= in)
            for (int t = 0; t < kTokenTiles; ++t)
                for (int i = 0; i < strip[t].num_elements; ++i) {
                    total[t].x[i] += strip[t].x[i];
                    strip[t].x[i] = 0.0f;
                }
    }

    __syncthreads();  // `tokens` is no longer needed: reuse it for the results
    static_assert(sizeof(tokens) >= kOutTiles * kTile * kTile * sizeof(float), "no room for results");
    float* result = reinterpret_cast<float*>(tokens) + warp * kTile * kTile;
    for (int t = 0; t < kTokenTiles; ++t) {
        wmma::store_matrix_sync(result, total[t], kTile, wmma::mem_row_major);
        for (int e = lane; e < kTile * kTile; e += kWarp) {
            const int r = row0 + t * kTile + e / kTile, o = out0 + warp * kTile + e % kTile;
            if (r < rows && o < out) y[static_cast<size_t>(r) * out + o] = result[e] / scales[r];
        }
        // The next store reuses this warp's part of `result`: all lanes must
        // have read theirs. Only this warp is involved, so no block-wide wait.
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// Rotary position embedding: one thread per rotated pair. See apply_rope in
// ops.cpp for the math.
// ---------------------------------------------------------------------------
__global__ void rope_kernel(float* x, const int32_t* positions, const float* inv_freq, int cols,
                            int head_dim, size_t n_pairs) {
    const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const int half = head_dim / 2;
    const int row = static_cast<int>(p / (cols / 2));
    const int in_row = static_cast<int>(p % (cols / 2));
    const int head = in_row / half, i = in_row % half;
    float* vec = x + static_cast<size_t>(row) * cols + head * head_dim;
    float s, c;
    sincosf(static_cast<float>(positions[row]) * inv_freq[i], &s, &c);
    const float a = vec[i], b = vec[i + half];
    vec[i] = a * c - b * s;
    vec[i + half] = b * c + a * s;
}

// ---------------------------------------------------------------------------
// Attention: first the new keys and values go into the caches, then one block
// per (head, up to ROWS new tokens).
//
// REVIEW(gpu-attention): The block computes scores over all earlier positions,
// their softmax, and the weighted sum of values, without leaving the GPU. Work
// is divided so memory reads stay coalesced: with W warps, warp w takes
// positions w, w + W, w + 2 W, ..., and the 32 lanes of a warp split ONE key (or
// value) vector between them, so a warp always reads consecutive numbers. The
// scores live in shared memory, which limits the context to 8,192 tokens in decode.
// In a prompt, neighboring tokens need the same keys and values, so one block
// handles up to 4 tokens and uses everything it reads for each of them.
// ---------------------------------------------------------------------------
__global__ void append_kernel(AttentionArgs a, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int kv_dim = a.n_kv_heads * a.head_dim;
    const int row = static_cast<int>(i / kv_dim);
    const CachePtr c = a.caches[a.item[row]];
    const size_t to = static_cast<size_t>(a.positions[row]) * kv_dim + i % kv_dim;
    c.k[to] = a.k[i];
    c.v[to] = a.v[i];
}

// REVIEW(memory-latency): One read from GPU memory takes hundreds of cycles, but
// many can be under way at once, so there must be enough warps to keep the GPU
// busy while others wait. In prefill there are thousands of blocks. In decode
// there are only as many as heads, so each gets 1024 threads instead of 256.
//
// REVIEW(register-arrays): Small arrays such as q and acc below live in registers
// only if every index is known at compile time; otherwise the compiler moves
// them to "local" memory, which is ordinary slow GPU memory. So the loops here
// have constant bounds (which lets the compiler unroll them) and test inside
// whether there is anything to do. Loops up to n or hd were 2 to 3 times slower.
constexpr int kMaxLaneElems = 4;  // so head_dim can be at most 128
constexpr int kDecodeRows = 4;    // up to this many tokens, use the decode shape
constexpr int kDecodeBlock = 1024;

template <int THREADS, int ROWS>
__global__ void attention_kernel(AttentionArgs a, int max_context) {
    extern __shared__ float shared[];
    constexpr int warps = THREADS / kWarp;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int h = blockIdx.x, hd = a.head_dim, kv_dim = a.n_kv_heads * hd;
    const int kv_h = h / (a.n_heads / a.n_kv_heads);
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    float* partial = shared;                                     // [warps][hd]; also reduction scratch
    auto scores = [&](int r) { return shared + warps * hd + r * max_context; };  // [ROWS][max_context]

    // Rows of different sequences have different caches: one run at a time.
    const int end = min(static_cast<int>(blockIdx.y + 1) * ROWS, a.rows);
    for (int t0 = blockIdx.y * ROWS, n; t0 < end; t0 += n) {
        for (n = 1; t0 + n < end && a.item[t0 + n] == a.item[t0];) ++n;
        const CachePtr cache = a.caches[a.item[t0]];
        const float* k = cache.k + kv_h * hd;
        const float* v = cache.v + kv_h * hd;
        const int first_ctx = a.positions[t0] + 1;  // causal: row r sees first_ctx + r positions
        const int ctx = first_ctx + n - 1;
        __syncthreads();

        // 1. Scores: dot(q, key s) / sqrt(head_dim).
        float q[ROWS][kMaxLaneElems] = {};
        for (int r = 0; r < ROWS; ++r) if (r < n)
            for (int j = 0, i = lane; j < kMaxLaneElems; ++j, i += kWarp) if (i < hd)
                q[r][j] = a.q[static_cast<size_t>(t0 + r) * a.n_heads * hd + h * hd + i];
        for (int s = warp; s < ctx; s += warps) {
            float key[kMaxLaneElems] = {};
            for (int j = 0, i = lane; j < kMaxLaneElems; ++j, i += kWarp) if (i < hd)
                key[j] = k[static_cast<size_t>(s) * kv_dim + i];
            for (int r = 0; r < ROWS; ++r) {
                if (r >= n) break;
                float dot = 0.0f;
                for (int j = 0; j < kMaxLaneElems; ++j) dot += q[r][j] * key[j];
                dot = warp_reduce(dot, Sum{});
                if (lane == 0) scores(r)[s] = dot * scale;
            }
        }
        __syncthreads();

        // 2. Softmax (subtracting the maximum keeps exp() from overflowing).
        // Later tokens get weight 0.
        float sum[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            if (r >= n) break;
            float* w = scores(r);
            float m = -INFINITY;
            for (int s = threadIdx.x; s < first_ctx + r; s += THREADS) m = fmaxf(m, w[s]);
            m = block_reduce<warps>(m, partial, Max{});
            float part = 0.0f;
            for (int s = threadIdx.x; s < ctx; s += THREADS) {
                w[s] = s < first_ctx + r ? expf(w[s] - m) : 0.0f;
                part += w[s];
            }
            sum[r] = block_reduce<warps>(part, partial, Sum{});
        }

        // 3. Weighted sum of values: each warp over its own positions, then the
        // warps' partial vectors are added up.
        float acc[ROWS][kMaxLaneElems] = {};
        for (int s = warp; s < ctx; s += warps) {
            float val[kMaxLaneElems] = {};
            for (int j = 0, i = lane; j < kMaxLaneElems; ++j, i += kWarp) if (i < hd)
                val[j] = v[static_cast<size_t>(s) * kv_dim + i];
            for (int r = 0; r < ROWS; ++r) {
                if (r >= n) break;
                const float p = scores(r)[s];
                for (int j = 0; j < kMaxLaneElems; ++j) acc[r][j] += p * val[j];
            }
        }
        for (int r = 0; r < ROWS; ++r) {
            if (r >= n) break;
            for (int j = 0, i = lane; j < kMaxLaneElems; ++j, i += kWarp) if (i < hd) partial[warp * hd + i] = acc[r][j];
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < hd) {
                float total = 0.0f;
                for (int w = 0; w < warps; ++w) total += partial[w * hd + threadIdx.x];
                a.out[static_cast<size_t>(t0 + r) * a.n_heads * hd + h * hd + threadIdx.x] = total / sum[r];
            }
            __syncthreads();
        }
    }
}

unsigned blocks_for(size_t n) { return static_cast<unsigned>(div_up<size_t>(n, kBlock)); }

}  // namespace

template <typename WT>
void embed(const WT* W, const int32_t* ids, float* out, int rows, int cols, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * cols;
    embed_kernel<WT><<<blocks_for(n), kBlock, 0, stream>>>(W, ids, out, cols, n);
    check(cudaGetLastError(), "embed");
}

void add(float* a, const float* b, size_t n, cudaStream_t stream) {
    add_kernel<<<blocks_for(n), kBlock, 0, stream>>>(a, b, n);
    check(cudaGetLastError(), "add");
}

void silu_mul(float* gate, const float* up, size_t n, cudaStream_t stream) {
    silu_mul_kernel<<<blocks_for(n), kBlock, 0, stream>>>(gate, up, n);
    check(cudaGetLastError(), "silu_mul");
}

void rmsnorm(const float* x, const float* weight, float* y, int rows, int cols, float eps,
             cudaStream_t stream) {
    rmsnorm_kernel<<<rows, kBlock, 0, stream>>>(x, weight, y, cols, eps);
    check(cudaGetLastError(), "rmsnorm");
}

template <typename WT>
void linear(const float* x, const WT* W, float* y, int rows, int in, int out, cudaStream_t stream) {
    const int blocks = div_up(out, kWarps);
    while (rows > 0) {  // the largest group of tokens there is a kernel for
        int r;
        if (rows >= 8) matvec_kernel<WT, 8><<<blocks, kBlock, 0, stream>>>(x, W, y, in, out), r = 8;
        else if (rows >= 4) matvec_kernel<WT, 4><<<blocks, kBlock, 0, stream>>>(x, W, y, in, out), r = 4;
        else if (rows >= 2) matvec_kernel<WT, 2><<<blocks, kBlock, 0, stream>>>(x, W, y, in, out), r = 2;
        else matvec_kernel<WT, 1><<<blocks, kBlock, 0, stream>>>(x, W, y, in, out), r = 1;
        x += static_cast<size_t>(r) * in;
        y += static_cast<size_t>(r) * out;
        rows -= r;
    }
    check(cudaGetLastError(), "linear");
}

size_t tensor_core_scratch_bytes(int rows, int in) {
    const size_t padded = div_up(rows, kTile) * kTile;
    return 2 * padded * in * sizeof(__half) + rows * sizeof(float);
}

void linear_tensor_cores(const float* x, const uint16_t* W, float* y, void* scratch, int rows,
                         int in, int out, cudaStream_t stream) {
    if (in % kTile != 0 || out % kTile != 0)
        throw std::runtime_error("CUDA linear: tensor cores need multiples of 16");
    const int padded = div_up(rows, kTile) * kTile;
    __half* packed = static_cast<__half*>(scratch);
    float* scales = reinterpret_cast<float*>(packed + 2 * static_cast<size_t>(padded) * in);
    split_kernel<<<padded, kBlock, 0, stream>>>(x, packed, scales, rows, in);
    const dim3 grid(div_up(out, kOutTiles * kTile), div_up(rows, kTokenTiles * kTile));
    tensor_core_kernel<<<grid, kCoreBlock, 0, stream>>>(packed, reinterpret_cast<const __half*>(W), y,
                                                    scales, rows, in, out);
    check(cudaGetLastError(), "linear (tensor cores)");
}

void rope(float* x, const int32_t* positions, const float* inv_freq, int rows, int cols,
          int head_dim, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * (cols / 2);
    rope_kernel<<<blocks_for(n), kBlock, 0, stream>>>(x, positions, inv_freq, cols, head_dim, n);
    check(cudaGetLastError(), "rope");
}

void attention(const AttentionArgs& a, int max_context, cudaStream_t stream) {
    if (a.head_dim > kMaxLaneElems * kWarp)
        throw std::runtime_error("CUDA attention: head_dim above 128 is not supported");
    const size_t n = static_cast<size_t>(a.rows) * a.n_kv_heads * a.head_dim;
    append_kernel<<<blocks_for(n), kBlock, 0, stream>>>(a, n);

    // The first shape whose shared memory fits: long contexts leave room for
    // the scores of fewer tokens.
    constexpr size_t kMaxShared = 48 * 1024;
    bool launched = false;
    auto launch = [&](auto kernel, int threads, int rows) {
        const size_t shared =
            sizeof(float) * (static_cast<size_t>(threads / kWarp) * a.head_dim + static_cast<size_t>(rows) * max_context);
        if (launched || shared > kMaxShared) return;
        kernel<<<dim3(a.n_heads, div_up(a.rows, rows)), threads, shared, stream>>>(a, max_context);
        launched = true;
    };
    if (a.rows <= kDecodeRows) launch(attention_kernel<kDecodeBlock, 1>, kDecodeBlock, 1);
    launch(attention_kernel<kBlock, 4>, kBlock, 4);
    launch(attention_kernel<kBlock, 1>, kBlock, 1);
    if (!launched) throw std::runtime_error("CUDA attention: the context is too long for shared memory");
    check(cudaGetLastError(), "attention");
}

template void embed(const float*, const int32_t*, float*, int, int, cudaStream_t);
template void embed(const uint16_t*, const int32_t*, float*, int, int, cudaStream_t);
template void linear(const float*, const float*, float*, int, int, int, cudaStream_t);
template void linear(const float*, const uint16_t*, float*, int, int, int, cudaStream_t);

}  // namespace engine::cuda
