// GPU against CPU: every backend operation on random inputs, then the tiny
// model end to end. Only built with -DENGINE_CUDA=ON.
//
// The GPU adds the same numbers in a different order, so results differ in the
// last bits: values are compared with a tolerance relative to the size of the
// terms that were added, not for equality.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "backend.h"
#include "engine.h"
#include "model.h"
#include "ops.h"
#include "test_paths.h"
#include "verify.h"

namespace engine {
namespace {

std::shared_ptr<Backend> gpu() {
    static const std::shared_ptr<Backend> b = make_backend("cuda");
    return b;
}

Matrix random_matrix(size_t rows, size_t cols, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    Matrix m(rows, cols);
    for (float& v : m.data) v = dist(rng);
    return m;
}

Tensor to(Backend& b, const Matrix& m) { return b.upload(m.data.data(), m.rows, m.cols); }

void expect_close(const Matrix& got, const Matrix& want, float tolerance) {
    ASSERT_EQ(got.rows, want.rows);
    ASSERT_EQ(got.cols, want.cols);
    EXPECT_LE(max_abs_diff(got.data.data(), want.data.data(), got.data.size()), tolerance);
}

std::vector<uint16_t> to_halves(const Matrix& m) {
    std::vector<uint16_t> h(m.data.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = float_to_half(m.data[i]);
    return h;
}

// The inputs of a step with these ids or positions, for a single operation.
StepInputs with_ids(std::vector<int32_t> ids) {
    StepInputs in;
    in.items = {{0, ids.size(), 0}};
    in.positions.assign(ids.size(), 0);
    in.ids = std::move(ids);
    return in;
}
StepInputs with_positions(std::vector<int32_t> positions) {
    StepInputs in = with_ids(std::vector<int32_t>(positions.size(), 0));
    in.positions = std::move(positions);
    return in;
}

TEST(Cuda, UploadDownloadAndCopyRows) {
    const Matrix a = random_matrix(7, 33, 1), b = random_matrix(9, 33, 2);
    const Tensor ta = to(*gpu(), a);
    Tensor tb = to(*gpu(), b);
    EXPECT_EQ(gpu()->download(ta).data, a.data);
    gpu()->copy_rows(ta, 2, tb, 5, 3);
    const Matrix got = gpu()->download(tb);
    for (size_t r = 0; r < 9; ++r)
        for (size_t c = 0; c < 33; ++c)
            EXPECT_EQ(got.row(r)[c], r >= 5 && r < 8 ? a.row(r - 3)[c] : b.row(r)[c]);
}

TEST(Cuda, EmbedAllHalvesAndFloats) {
    // Every one of the 65,536 half values, laid out as a [256, 256] table.
    std::vector<uint16_t> halves(65536);
    for (size_t i = 0; i < halves.size(); ++i) halves[i] = static_cast<uint16_t>(i);
    std::vector<int32_t> ids;
    for (int i = 255; i >= 0; --i) ids.push_back(i);
    const Weight wc = cpu_backend()->place(WeightRef(halves.data()), 256, 256);
    const Weight wg = gpu()->place(WeightRef(halves.data()), 256, 256);
    const Matrix want = cpu_backend()->download(cpu_backend()->embed(wc, with_ids(ids), 256));
    const Matrix got = gpu()->download(gpu()->embed(wg, with_ids(ids), 256));
    for (size_t i = 0; i < want.data.size(); ++i) {
        if (std::isnan(want.data[i])) EXPECT_TRUE(std::isnan(got.data[i]));
        else EXPECT_EQ(got.data[i], want.data[i]);
    }
    const Matrix f = random_matrix(5, 40, 3);
    const Weight wf = gpu()->place(WeightRef(f.data.data()), 5, 40);
    const Matrix row = gpu()->download(gpu()->embed(wf, with_ids({4, 0, 4}), 40));
    for (size_t c = 0; c < 40; ++c) {
        EXPECT_EQ(row.row(0)[c], f.row(4)[c]);
        EXPECT_EQ(row.row(1)[c], f.row(0)[c]);
        EXPECT_EQ(row.row(2)[c], f.row(4)[c]);
    }
}

TEST(Cuda, AddAndSiluMul) {
    for (size_t cols : {1u, 255u, 256u, 1537u}) {
        const Matrix a = random_matrix(3, cols, 4, 5.0f), b = random_matrix(3, cols, 5);
        Matrix sum = a, prod = a;
        for (size_t i = 0; i < a.data.size(); ++i) {
            sum.data[i] += b.data[i];
            prod.data[i] = silu(a.data[i]) * b.data[i];
        }
        Tensor t = to(*gpu(), a);
        gpu()->add(t, to(*gpu(), b));
        EXPECT_EQ(gpu()->download(t).data, sum.data);  // one rounding: exactly equal
        Tensor g = to(*gpu(), a);
        gpu()->silu_mul(g, to(*gpu(), b));
        expect_close(gpu()->download(g), prod, 1e-5f);
    }
}

TEST(Cuda, RmsNorm) {
    for (size_t cols : {1u, 31u, 256u, 576u, 2048u}) {
        Matrix x = random_matrix(5, cols, 6, 3.0f);
        std::fill(x.row(2), x.row(2) + cols, 0.0f);  // eps must prevent 0 / 0
        const Matrix w = random_matrix(1, cols, 7);
        const Matrix want = rmsnorm(x, w.data.data(), 1e-5f);
        expect_close(gpu()->download(gpu()->rmsnorm(to(*gpu(), x), to(*gpu(), w), 1e-5f)), want, 2e-5f);
    }
}

// The matrix product in double precision. The CPU's float32 result is not a
// good enough reference: adding hundreds of terms one after the other loses
// more digits than the GPU's tree-shaped sum (measured: 7 to 11 times more).
Matrix exact_linear(const Matrix& x, const Matrix& w) {
    Matrix y(x.rows, w.rows);
    for (size_t r = 0; r < x.rows; ++r)
        for (size_t o = 0; o < w.rows; ++o) {
            double sum = 0.0;
            for (size_t i = 0; i < x.cols; ++i) sum += static_cast<double>(x.row(r)[i]) * w.row(o)[i];
            y.row(r)[o] = static_cast<float>(sum);
        }
    return y;
}

// Shapes include every group size of the kernels, sizes that are not a
// multiple of a block, warp or tile, and the real layers' shapes.
TEST(Cuda, Linear) {
    struct Shape { size_t rows, in, out; };
    for (const Shape s : {Shape{1, 64, 64}, Shape{1, 576, 1536}, Shape{1, 1536, 576}, Shape{1, 30, 9},
                          Shape{1, 4, 1}, Shape{2, 128, 100}, Shape{3, 132, 33}, Shape{8, 64, 7},
                          Shape{15, 192, 65}, Shape{16, 576, 192}, Shape{31, 260, 129},
                          Shape{33, 576, 576}, Shape{64, 96, 64}, Shape{77, 61, 50},
                          Shape{130, 576, 1537}, Shape{40, 2048, 130},
                          // tensor cores: full and partial blocks of tokens, outputs and inputs
                          Shape{9, 16, 16}, Shape{64, 64, 128}, Shape{65, 80, 144}, Shape{200, 576, 1536},
                          Shape{17, 1536, 576}, Shape{100, 2048, 256}, Shape{20, 8192, 64},
                          Shape{1, 8192, 64}}) {
        const Matrix x = random_matrix(s.rows, s.in, 8);
        const Matrix w = random_matrix(s.out, s.in, 9);
        const std::vector<uint16_t> h = to_halves(w);
        Matrix wh = w;  // the values the halves really hold
        for (size_t i = 0; i < h.size(); ++i) wh.data[i] = half_to_float(h[i]);
        const float tol = 1.5e-6f * std::sqrt(static_cast<float>(s.in));
        SCOPED_TRACE(std::to_string(s.rows) + " x " + std::to_string(s.in) + " -> " + std::to_string(s.out));
        const Weight gw = gpu()->place(WeightRef(w.data.data()), s.out, s.in);
        const Weight gh = gpu()->place(WeightRef(h.data()), s.out, s.in);
        expect_close(gpu()->download(gpu()->linear(to(*gpu(), x), gw, s.out)), exact_linear(x, w), tol);
        expect_close(gpu()->download(gpu()->linear(to(*gpu(), x), gh, s.out)), exact_linear(x, wh), tol);
    }
}

// The tensor cores compute in float16, which overflows at 65,504 and has few
// digits near zero: rows of very different sizes must all stay accurate, and
// one row's size must not affect another's.
TEST(Cuda, LinearKeepsAccuracyAtAnyScale) {
    Matrix x = random_matrix(20, 128, 30);
    const float sizes[] = {1e6f, 1e-6f, 1.0f, 1e20f, 1e-20f};
    for (size_t r = 0; r < x.rows; ++r)
        for (size_t c = 0; c < x.cols; ++c) x.row(r)[c] *= sizes[r % 5];
    x.row(2)[7] = 5000.0f;                               // one large value among small ones
    std::fill(x.row(7), x.row(7) + x.cols, 0.0f);        // an all-zero row
    const Matrix w = random_matrix(48, 128, 31);
    const std::vector<uint16_t> h = to_halves(w);
    Matrix wh = w;
    for (size_t i = 0; i < h.size(); ++i) wh.data[i] = half_to_float(h[i]);
    const Matrix want = exact_linear(x, wh);
    const Matrix got = gpu()->download(gpu()->linear(to(*gpu(), x), gpu()->place(WeightRef(h.data()), 48, 128), 48));
    for (size_t r = 0; r < x.rows; ++r) {
        float largest = 0.0f;
        for (size_t c = 0; c < x.cols; ++c) largest = std::max(largest, std::fabs(x.row(r)[c]));
        for (size_t o = 0; o < 48; ++o)
            EXPECT_NEAR(got.row(r)[o], want.row(r)[o], 1e-5f * largest) << "row " << r;
    }
}

std::vector<float> inv_freqs(size_t head_dim) {
    std::vector<float> f(head_dim / 2);
    for (size_t i = 0; i < f.size(); ++i)
        f[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    return f;
}

TEST(Cuda, Rope) {
    const std::vector<float> f = inv_freqs(64);
    const Matrix x = random_matrix(4, 3 * 64, 10);
    const std::vector<int32_t> positions = {0, 1, 500, 8191};
    Tensor c = to(*cpu_backend(), x), g = to(*gpu(), x);
    cpu_backend()->rope(c, 64, with_positions(positions), cpu_backend()->upload(f.data(), 1, f.size()));
    gpu()->rope(g, 64, with_positions(positions), gpu()->upload(f.data(), 1, f.size()));
    expect_close(gpu()->download(g), cpu_backend()->download(c), 2e-6f);
    // Other positions afterwards: the backend remembers the last ones it saw.
    Tensor c2 = to(*cpu_backend(), x), g2 = to(*gpu(), x);
    cpu_backend()->rope(c2, 64, with_positions({3, 2, 1, 0}), cpu_backend()->upload(f.data(), 1, f.size()));
    gpu()->rope(g2, 64, with_positions({3, 2, 1, 0}), gpu()->upload(f.data(), 1, f.size()));
    expect_close(gpu()->download(g2), cpu_backend()->download(c2), 2e-6f);
}

TEST(Cuda, Attention) {
    struct Case { size_t heads, kv, hd; std::vector<std::pair<size_t, size_t>> items; };  // {start, n}
    for (const Case& c : {Case{9, 3, 64, {{0, 1}}}, Case{9, 3, 64, {{0, 20}}}, Case{32, 32, 64, {{700, 1}}},
                          Case{4, 2, 16, {{3, 5}, {0, 1}, {300, 2}}}, Case{2, 1, 128, {{8, 9}}},
                          Case{1, 1, 6, {{40, 3}}}, Case{3, 3, 64, {{1023, 1}, {1024, 1}}},
                          Case{2, 2, 64, {{8190, 1}}},
                          Case{2, 2, 64, {{4000, 6}}}}) {  // too long for groups of 4 tokens
        const size_t layers = 2, layer = 1;  // layer 0's caches must stay untouched
        Backend* const backends[] = {cpu_backend().get(), gpu().get()};
        Matrix out[2];
        std::vector<Matrix> stored[2];
        for (int d = 0; d < 2; ++d) {
            Backend& b = *backends[d];
            StepInputs in;
            for (const auto& [start, n] : c.items) {
                in.items.push_back({in.positions.size(), n, start});
                for (size_t t = 0; t < n; ++t) in.positions.push_back(int32_t(start + t));
            }
            const size_t rows = in.positions.size();
            in.ids.assign(rows, 0);
            for (size_t l = 0; l < layers; ++l)
                for (size_t i = 0; i < c.items.size(); ++i) {
                    // Everything from `start` on holds huge numbers: a new row that is
                    // not stored, or a read beyond the sequence, would show.
                    const size_t len = c.items[i].first + c.items[i].second + 2;
                    Matrix k = random_matrix(len, c.kv * c.hd, unsigned(100 + 10 * l + i));
                    Matrix v = random_matrix(len, c.kv * c.hd, unsigned(200 + 10 * l + i));
                    for (size_t r = c.items[i].first; r < len; ++r)
                        for (size_t j = 0; j < v.cols; ++j) k.row(r)[j] = v.row(r)[j] = 1e6f;
                    in.caches.push_back({to(b, k), to(b, v)});
                }
            const Matrix q = random_matrix(rows, c.heads * c.hd, 11, 2.0f);
            const Matrix k = random_matrix(rows, c.kv * c.hd, 12), v = random_matrix(rows, c.kv * c.hd, 13);
            out[d] = b.download(b.attention(to(b, q), to(b, k), to(b, v), in, layer, {c.heads, c.kv, c.hd}));
            for (const StepInputs::Cache& cache : in.caches) {
                stored[d].push_back(b.download(cache.k));
                stored[d].push_back(b.download(cache.v));
            }
        }
        expect_close(out[1], out[0], 3e-5f);
        for (size_t i = 0; i < stored[0].size(); ++i) EXPECT_EQ(stored[1][i].data, stored[0][i].data) << i;
    }
}

// Scores 200 apart, the newest token's the largest: every token attends only to
// itself, so its output is its own value. If the maximum missed the newest
// token, exp(200) would overflow.
TEST(Cuda, AttentionWithFarApartScores) {
    const size_t n = 6, hd = 64;
    Matrix q(n, hd), k(n, hd);
    const Matrix v = random_matrix(n, hd, 21);
    for (size_t t = 0; t < n; ++t)
        for (size_t j = 0; j < hd; ++j) q.row(t)[j] = 5.0f, k.row(t)[j] = 5.0f * float(t + 1);
    StepInputs in;
    in.items.push_back({0, n, 0});
    for (size_t t = 0; t < n; ++t) in.positions.push_back(int32_t(t));
    in.ids.assign(n, 0);
    Backend& b = *gpu();
    in.caches.push_back({b.alloc(n, hd), b.alloc(n, hd)});
    const Matrix out = b.download(b.attention(to(b, q), to(b, k), to(b, v), in, 0, {1, 1, hd}));
    expect_close(out, v, 1e-6f);
}

TEST(CudaModel, TinyModelsMatchPyTorch) {
    for (const char* dir : {"tests/fixtures/tiny", "tests/fixtures/tiny-f16"}) {
        WeightFile weights(test::source_path(std::string(dir) + "/model.bin"));
        WeightFile reference(test::source_path(std::string(dir) + "/reference.bin"));
        const Model model(weights, gpu());
        const VerifyReport r = verify(model, reference, kGreedyTokens);
        EXPECT_TRUE(r.passed(1e-4f)) << dir << "\n" << format_report(r);
    }
}

// A sequence fed in pieces, in a batch with another, and from a copied cache
// gives the logits of feeding it whole.
TEST(CudaModel, PiecesBatchesAndCopiedCaches) {
    WeightFile weights(test::kTinyModel);
    const Model model(weights, gpu());
    const int32_t vocab = static_cast<int32_t>(model.config().vocab_size);
    std::vector<int32_t> a, b;
    for (int i = 0; i < 12; ++i) a.push_back((i * 37 + 5) % vocab);
    for (int i = 0; i < 7; ++i) b.push_back((i * 11 + 3) % vocab);
    const Matrix wa = model.forward(a, true), wb = model.forward(b, true);

    KVCache ca(model.config(), 16, gpu()), cb(model.config(), 16, gpu());
    model.forward({a[0], a[1], a[2], a[3], a[4]}, ca);
    const std::vector<int32_t> rest(a.begin() + 5, a.end());
    KVCache copy = ca, restored(model.config(), 16, gpu());
    restored.copy_prefix(ca.prefix(5), 5);
    const Matrix both = model.forward_batch({{rest.data(), rest.size(), &ca}, {b.data(), b.size(), &cb}});
    for (size_t c = 0; c < both.cols; ++c) {
        EXPECT_NEAR(both.row(0)[c], wa.row(0)[c], 1e-4f);
        EXPECT_NEAR(both.row(1)[c], wb.row(0)[c], 1e-4f);
    }
    expect_close(model.forward(rest, copy, true), wa, 1e-4f);  // ca moved on; the copy did not
    expect_close(model.forward(rest, restored, true), wa, 1e-4f);
}

// Decode steps are recorded once and replayed. One recording must serve
// different sequences, growing contexts, batches whose members change, and
// must not be disturbed by other work in between.
TEST(CudaModel, ReplayedStepsMatchTheCpu) {
    WeightFile weights(test::kTinyModel);
    const Model on_gpu(weights, gpu()), on_cpu(weights);
    const int32_t vocab = static_cast<int32_t>(on_gpu.config().vocab_size);
    struct Pair { KVCache g, c; };
    std::vector<Pair> seqs;
    for (int s = 0; s < 4; ++s) {
        seqs.push_back({KVCache(on_gpu.config(), 40, gpu()), KVCache(on_cpu.config(), 40)});
        std::vector<int32_t> prompt;
        for (int i = 0; i <= 3 * s; ++i) prompt.push_back((i * 7 + s) % vocab);
        expect_close(on_gpu.forward(prompt, seqs.back().g, true), on_cpu.forward(prompt, seqs.back().c, true), 1e-4f);
    }
    int32_t next = 1;
    for (const std::vector<int>& batch : std::vector<std::vector<int>>{
             {0}, {1}, {0}, {0, 1}, {2, 3}, {3, 0}, {1}, {0, 1, 2, 3}, {3}, {2, 1}, {0, 1, 2, 3}}) {
        std::vector<int32_t> ids;
        for (size_t i = 0; i < batch.size(); ++i) ids.push_back(next = (next * 31 + 7) % vocab);
        std::vector<BatchItem> gi, ci;
        for (size_t i = 0; i < batch.size(); ++i) {
            gi.push_back({&ids[i], 1, &seqs[size_t(batch[i])].g});
            ci.push_back({&ids[i], 1, &seqs[size_t(batch[i])].c});
        }
        expect_close(on_gpu.forward_batch(gi), on_cpu.forward_batch(ci), 1e-4f);
        // Other work that takes and returns GPU memory of the same sizes.
        KVCache other(on_gpu.config(), 40, gpu());
        on_gpu.forward({5, 6, 7}, other, true);
    }
}

TEST(CudaModel, RejectsWhatItCannotRun) {
    WeightFile q8(test::source_path("tests/fixtures/tiny-q8/model.bin"));
    EXPECT_THROW(Model(q8, gpu()), std::runtime_error);
    WeightFile weights(test::kTinyModel);
    const Model model(weights, gpu());
    KVCache on_cpu(model.config(), 4);
    EXPECT_THROW(model.forward({1}, on_cpu), std::runtime_error);
    KVCache on_gpu(model.config(), 4, gpu());
    EXPECT_THROW(on_gpu.copy_prefix(on_cpu, 0), std::runtime_error);
}

}  // namespace
}  // namespace engine
