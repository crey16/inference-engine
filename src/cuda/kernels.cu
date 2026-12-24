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
__host__ __device__ T div_up(T a, T b) { return (a + b - 1) / b; }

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
// REVIEW(tiled-matmul): A warp computes 16 outputs for 32 tokens. Each weight
// it reads is used for 32 tokens, so prefill needs 1/32 of the memory traffic
// per token that decode needs, and arithmetic becomes the limit instead. The 8
// warps of a block work on the same 64 tokens, so after one of them has read a
// tile of tokens the others find it in the SM's cache.
// ---------------------------------------------------------------------------
constexpr int kTile = 16;                  // tensor-core tile side
// REVIEW(occupancy): Why 32 tokens and not 64 or 128? Every thread keeps its
// running sums in registers, and a processor (SM) has a fixed number of them to
// share out. More tokens per block = more sums per thread = fewer blocks at
// once = nothing else to work on while a load is under way. With too few
// tokens the weights are read too often. Measured in docs/cuda.md.
constexpr int kTileRows = 32;              // tokens per block (a multiple of 16)
constexpr int kTileOuts = kTile * kWarps;  // outputs per block
constexpr int kStripSteps = 16;            // steps of 16 inputs per strip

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
__global__ void tensor_core_kernel(const __half* packed, const __half* W, float* y,
                                   const float* scales, int rows, int in, int out) {
    namespace wmma = nvcuda::wmma;
    using Sums = wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>;
    using Tokens = wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, __half, wmma::row_major>;
    // W is [out, in] by rows; as the right-hand matrix we need its transpose,
    // which is the same memory read as column-major.
    using Weights = wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, __half, wmma::col_major>;
    __shared__ __align__(32) float result[kWarps][kTile][kTile];
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int row0 = blockIdx.y * kTileRows;
    const int out0 = blockIdx.x * kTileOuts + warp * kTile;  // this warp's first output
    const int n_tiles = min(div_up(rows - row0, kTile), kTileRows / kTile);
    if (out0 >= out) return;

    Sums total[kTileRows / kTile], strip[kTileRows / kTile];
    for (int t = 0; t < n_tiles; ++t) {
        wmma::fill_fragment(total[t], 0.0f);
        wmma::fill_fragment(strip[t], 0.0f);
    }
    for (int k = 0; k < in; k += kTile) {
        Weights w;
        wmma::load_matrix_sync(w, W + static_cast<size_t>(out0) * in + k, in);
        const bool strip_ends = (k / kTile) % kStripSteps == kStripSteps - 1 || k + kTile >= in;
        for (int t = 0; t < n_tiles; ++t) {
            const __half* tile = packed + packed_index(row0 + t * kTile, k, in);
            Tokens a;
            Sums part;
            wmma::fill_fragment(part, 0.0f);
            wmma::load_matrix_sync(a, tile + kTile * kTile, kTile);  // lo: the small terms first
            wmma::mma_sync(part, a, w, part);
            wmma::load_matrix_sync(a, tile, kTile);                  // hi
            wmma::mma_sync(part, a, w, part);
            for (int i = 0; i < part.num_elements; ++i) {
                strip[t].x[i] += part.x[i];
                if (strip_ends) {
                    total[t].x[i] += strip[t].x[i];
                    strip[t].x[i] = 0.0f;
                }
            }
        }
    }

    for (int t = 0; t < n_tiles; ++t) {
        wmma::store_matrix_sync(&result[warp][0][0], total[t], kTile, wmma::mem_row_major);
        for (int e = lane; e < kTile * kTile; e += kWarp) {
            const int r = row0 + t * kTile + e / kTile, c = e % kTile;
            if (r < rows) y[static_cast<size_t>(r) * out + out0 + c] = result[warp][e / kTile][c] / scales[r];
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
// per (head, new token).
//
// REVIEW(gpu-attention): The block computes scores over all earlier positions,
// their softmax, and the weighted sum of values, without leaving the GPU. Work
// is divided so memory reads stay coalesced: with W warps, warp w takes
// positions w, w + W, w + 2 W, ..., and the 32 lanes of a warp split ONE key (or
// value) vector between them, so a warp always reads consecutive numbers. The scores live in
// shared memory, which limits the context to about 12,000 tokens.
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

//
// REVIEW(memory-latency): One read from GPU memory takes hundreds of cycles, but
// many can be under way at once. In decode there are only as many blocks as
// heads, so warps that read one key, wait, read the next, wait, ... leave the
// GPU mostly idle. There each warp requests AHEAD = 4 keys before it uses the
// first, and a block has 1024 threads. In prefill thousands of blocks take
// turns, which hides the waiting already; fetching ahead only costs registers,
// so fewer blocks fit, and it is slower. Measured in docs/cuda.md.
constexpr int kMaxLaneElems = 4;  // so head_dim can be at most 128
constexpr int kDecodeRows = 4;    // up to this many tokens, use the decode shape
constexpr int kDecodeBlock = 1024;

template <int THREADS, int AHEAD>
__global__ void attention_kernel(AttentionArgs a) {
    extern __shared__ float shared[];
    constexpr int warps = THREADS / kWarp;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int h = blockIdx.x, t = blockIdx.y;
    const int hd = a.head_dim, kv_dim = a.n_kv_heads * hd;
    const int kv_h = h / (a.n_heads / a.n_kv_heads);
    const int ctx = a.positions[t] + 1;  // causal: this position and all before it
    const CachePtr cache = a.caches[a.item[t]];
    float* partial = shared;                  // [warps][hd]; also reduction scratch
    float* scores = shared + warps * hd;      // [ctx]
    const float* q = a.q + static_cast<size_t>(t) * a.n_heads * hd + h * hd;
    const float* k = cache.k + kv_h * hd;
    const float* v = cache.v + kv_h * hd;

    // 1. Scores: dot(q, key s) / sqrt(head_dim).
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    float q_part[kMaxLaneElems] = {};
    for (int i = lane, j = 0; i < hd; i += kWarp, ++j) q_part[j] = q[i];
    for (int s0 = warp; s0 < ctx; s0 += AHEAD * warps) {
        float key[AHEAD][kMaxLaneElems];
        for (int u = 0; u < AHEAD && s0 + u * warps < ctx; ++u)
            for (int i = lane, j = 0; i < hd; i += kWarp, ++j)
                key[u][j] = k[static_cast<size_t>(s0 + u * warps) * kv_dim + i];
        for (int u = 0; u < AHEAD && s0 + u * warps < ctx; ++u) {
            float acc = 0.0f;
            for (int i = lane, j = 0; i < hd; i += kWarp, ++j) acc += q_part[j] * key[u][j];
            acc = warp_reduce(acc, Sum{});
            if (lane == 0) scores[s0 + u * warps] = acc * scale;
        }
    }
    __syncthreads();

    // 2. Softmax (subtracting the maximum keeps exp() from overflowing).
    float m = -INFINITY;
    for (int s = threadIdx.x; s < ctx; s += THREADS) m = fmaxf(m, scores[s]);
    m = block_reduce<warps>(m, partial, Max{});
    float sum = 0.0f;
    for (int s = threadIdx.x; s < ctx; s += THREADS) {
        scores[s] = expf(scores[s] - m);
        sum += scores[s];
    }
    sum = block_reduce<warps>(sum, partial, Sum{});

    // 3. Weighted sum of values: each warp over its own positions, then the
    // warps' partial vectors are added up.
    float acc[kMaxLaneElems] = {};
    for (int s0 = warp; s0 < ctx; s0 += AHEAD * warps) {
        float val[AHEAD][kMaxLaneElems];
        for (int u = 0; u < AHEAD && s0 + u * warps < ctx; ++u)
            for (int i = lane, j = 0; i < hd; i += kWarp, ++j)
                val[u][j] = v[static_cast<size_t>(s0 + u * warps) * kv_dim + i];
        for (int u = 0; u < AHEAD && s0 + u * warps < ctx; ++u) {
            const float p = scores[s0 + u * warps];
            for (int i = lane, j = 0; i < hd; i += kWarp, ++j) acc[j] += p * val[u][j];
        }
    }
    for (int i = lane, j = 0; i < hd; i += kWarp, ++j) partial[warp * hd + i] = acc[j];
    __syncthreads();
    if (threadIdx.x < hd) {
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += partial[w * hd + threadIdx.x];
        a.out[static_cast<size_t>(t) * a.n_heads * hd + h * hd + threadIdx.x] = total / sum;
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
    const dim3 grid(div_up(out, kTileOuts), div_up(rows, kTileRows));
    tensor_core_kernel<<<grid, kBlock, 0, stream>>>(packed, reinterpret_cast<const __half*>(W), y,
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
    constexpr size_t kMaxShared = 48 * 1024;
    auto shared_bytes = [&](int threads) {
        return sizeof(float) * (static_cast<size_t>(threads / kWarp) * a.head_dim + max_context);
    };
    const bool decode = a.rows <= kDecodeRows && shared_bytes(kDecodeBlock) <= kMaxShared;
    const int threads = decode ? kDecodeBlock : kBlock;
    const size_t shared = shared_bytes(threads);
    if (shared > kMaxShared)
        throw std::runtime_error("CUDA attention: the context is too long for shared memory");
    const size_t n = static_cast<size_t>(a.rows) * a.n_kv_heads * a.head_dim;
    append_kernel<<<blocks_for(n), kBlock, 0, stream>>>(a, n);
    (decode ? attention_kernel<kDecodeBlock, 4> : attention_kernel<kBlock, 1>)<<<dim3(a.n_heads, a.rows), threads, shared, stream>>>(a);
    check(cudaGetLastError(), "attention");
}

template void embed(const float*, const int32_t*, float*, int, int, cudaStream_t);
template void embed(const uint16_t*, const int32_t*, float*, int, int, cudaStream_t);
template void linear(const float*, const float*, float*, int, int, int, cudaStream_t);
template void linear(const float*, const uint16_t*, float*, int, int, int, cudaStream_t);

}  // namespace engine::cuda
