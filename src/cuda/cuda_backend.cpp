#include "cuda_backend.h"

#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>

#include "kernels.h"

namespace engine {

namespace {

using cuda::check;

// REVIEW(memory-pool): cudaMalloc and cudaFree are slow and cudaFree makes the
// CPU wait for the GPU, and a forward pass needs hundreds of temporary
// tensors. So freed memory goes on a list and the next request of the same
// size takes it from there.
//
// REVIEW(pool-safety): Memory is put on the list while kernels that use it may
// still be waiting to run. That is safe because everything goes through ONE
// stream, a queue that runs strictly in order: whatever reuses the memory was
// queued later, so it also runs later.
class Pool {
public:
    explicit Pool(cudaStream_t stream) : stream_(stream) {}
    ~Pool() { release_idle(); }

    void* get(size_t bytes) {
        bytes = round_up(bytes);
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            const auto it = idle_.find(bytes);
            if (it != idle_.end()) {
                void* p = it->second;
                idle_.erase(it);
                idle_bytes_ -= bytes;
                return p;
            }
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {  // full: give back what is idle, try again
            release_idle();
            check(cudaMalloc(&p, bytes), "out of GPU memory");
        }
        return p;
    }

    void put(void* p, size_t bytes) {
        bytes = round_up(bytes);
        const std::lock_guard<std::mutex> lock(mutex_);
        if (idle_bytes_ + bytes > kMaxIdle) {
            cudaFree(p);  // waits for the GPU to finish with it
            return;
        }
        idle_.emplace(bytes, p);
        idle_bytes_ += bytes;
    }

private:
    static constexpr size_t kMaxIdle = size_t{512} << 20;
    static size_t round_up(size_t b) { return (b + 4095) / 4096 * 4096; }

    void release_idle() {
        const std::lock_guard<std::mutex> lock(mutex_);
        cudaStreamSynchronize(stream_);
        for (const auto& [bytes, p] : idle_) cudaFree(p);
        idle_.clear();
        idle_bytes_ = 0;
    }

    cudaStream_t stream_;
    std::mutex mutex_;
    std::multimap<size_t, void*> idle_;
    size_t idle_bytes_ = 0;
};

// The stream and the pool, kept alive by every tensor made from them, so a
// tensor may outlive the backend object.
struct Device {
    cudaStream_t stream = nullptr;
    std::unique_ptr<Pool> pool;
    Device() {
        check(cudaStreamCreate(&stream), "creating a stream");
        pool = std::make_unique<Pool>(stream);
    }
    ~Device() {
        pool.reset();
        cudaStreamDestroy(stream);
    }
};

std::shared_ptr<void> allocate(const std::shared_ptr<Device>& dev, size_t bytes) {
    if (bytes == 0) bytes = 1;
    void* p = dev->pool->get(bytes);
    return std::shared_ptr<void>(p, [dev, bytes](void* q) { dev->pool->put(q, bytes); });
}

class CudaBackend final : public Backend {
public:
    CudaBackend() : dev_(std::make_shared<Device>()) {
        cudaDeviceProp prop;
        check(cudaGetDeviceProperties(&prop, 0), "reading the GPU's properties");
        name_ = std::string("cuda (") + prop.name + ")";
    }

    std::string name() const override { return name_; }

    Tensor alloc(size_t rows, size_t cols) override {
        Tensor t;
        t.rows = rows;
        t.cols = cols;
        t.storage = allocate(dev_, rows * cols * sizeof(float));
        t.data = static_cast<float*>(t.storage.get());
        return t;
    }

    Tensor upload(const float* src, size_t rows, size_t cols) override {
        Tensor t = alloc(rows, cols);
        copy_in(t.data, src, t.size() * sizeof(float));
        return t;
    }

    // REVIEW(async): Launching a kernel only queues it; the CPU runs ahead and
    // has usually queued a whole forward pass before the GPU is halfway. The
    // copy back is the one place where the CPU waits, so it is also where a
    // clock on the CPU has to stop for a timing to mean anything.
    Matrix download(const Tensor& t) override {
        Matrix m(t.rows, t.cols);
        check(cudaMemcpyAsync(m.data.data(), t.data, t.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream()), "copying from the GPU");
        check(cudaStreamSynchronize(stream()), "waiting for the GPU");
        return m;
    }

    void copy_rows(const Tensor& src, size_t src_row, Tensor& dst, size_t dst_row,
                   size_t n) override {
        if (src.cols != dst.cols || src_row + n > src.rows || dst_row + n > dst.rows)
            throw std::runtime_error("copy_rows: rows out of range");
        check(cudaMemcpyAsync(dst.data + dst_row * dst.cols, src.data + src_row * src.cols,
                              n * src.cols * sizeof(float), cudaMemcpyDeviceToDevice, stream()),
              "copying rows");
    }

    Weight place(WeightRef W, size_t rows, size_t cols) override {
        if (W.dtype != DType::F32 && W.dtype != DType::F16)
            throw std::runtime_error("the CUDA backend runs float32 and float16 models only "
                                     "(convert with tools/convert_model.py)");
        const size_t bytes = rows * cols * (W.dtype == DType::F16 ? 2 : 4);
        Weight w;
        w.storage = allocate(dev_, bytes);
        copy_in(w.storage.get(), W.data, bytes);
        w.ref.data = w.storage.get();
        w.ref.dtype = W.dtype;
        return w;
    }

    Tensor embed(const Weight& W, const std::vector<int32_t>& ids, size_t cols) override {
        const std::shared_ptr<void> on_gpu = upload_ints(ids);
        const auto* gpu_ids = static_cast<const int32_t*>(on_gpu.get());
        Tensor out = alloc(ids.size(), cols);
        if (W.ref.dtype == DType::F16)
            cuda::embed(W.ref.f16(), gpu_ids, out.data, int(out.rows), int(cols), stream());
        else
            cuda::embed(W.ref.f32(), gpu_ids, out.data, int(out.rows), int(cols), stream());
        return out;
    }

    void add(Tensor& a, const Tensor& b) override { cuda::add(a.data, b.data, a.size(), stream()); }

    void silu_mul(Tensor& gate, const Tensor& up) override {
        cuda::silu_mul(gate.data, up.data, gate.size(), stream());
    }

    Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) override {
        Tensor y = alloc(x.rows, x.cols);
        cuda::rmsnorm(x.data, weight.data, y.data, int(x.rows), int(x.cols), eps, stream());
        return y;
    }

    Tensor linear(const Tensor& x, const Weight& W, size_t out) override {
        Tensor y = alloc(x.rows, out);
        if (W.ref.dtype == DType::F16)
            cuda::linear(x.data, W.ref.f16(), y.data, int(x.rows), int(x.cols), int(out), stream());
        else
            cuda::linear(x.data, W.ref.f32(), y.data, int(x.rows), int(x.cols), int(out), stream());
        return y;
    }

    void rope(Tensor& x, size_t head_dim, const std::vector<int32_t>& positions,
              const Tensor& inv_freq) override {
        const std::shared_ptr<void> pos = positions_on_gpu(positions);
        cuda::rope(x.data, static_cast<const int32_t*>(pos.get()), inv_freq.data, int(x.rows),
                   int(x.cols), int(head_dim), stream());
    }

    Tensor attention(const Tensor& q, const std::vector<AttentionSpan>& spans,
                     const AttentionShape& shape) override {
        Tensor out = alloc(q.rows, q.cols);
        for (const AttentionSpan& s : spans) {
            cuda::AttentionArgs a;
            a.q = q.data + s.row * q.cols;
            a.k = s.k->data;
            a.v = s.v->data;
            a.out = out.data + s.row * q.cols;
            a.n = int(s.n);
            a.start = int(s.start);
            a.n_heads = int(shape.n_heads);
            a.n_kv_heads = int(shape.n_kv_heads);
            a.head_dim = int(shape.head_dim);
            cuda::attention(a, stream());
        }
        return out;
    }

private:
    cudaStream_t stream() const { return dev_->stream; }

    // The source may be reused as soon as this returns: ordinary ("pageable")
    // memory is first copied to a staging buffer owned by the driver.
    void copy_in(void* dst, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream()),
              "copying to the GPU");
    }

    std::shared_ptr<void> upload_ints(const std::vector<int32_t>& v) {
        std::shared_ptr<void> p = allocate(dev_, v.size() * sizeof(int32_t));
        copy_in(p.get(), v.data(), v.size() * sizeof(int32_t));
        return p;
    }

    // Every layer rotates q and k by the same positions: copy them over once
    // per forward pass, not twice per layer.
    std::shared_ptr<void> positions_on_gpu(const std::vector<int32_t>& positions) {
        const std::lock_guard<std::mutex> lock(positions_mutex_);
        if (!positions_gpu_ || positions != positions_) {
            positions_gpu_ = upload_ints(positions);
            positions_ = positions;
        }
        return positions_gpu_;
    }

    std::shared_ptr<Device> dev_;
    std::string name_;
    std::mutex positions_mutex_;
    std::vector<int32_t> positions_;
    std::shared_ptr<void> positions_gpu_;
};

}  // namespace

std::shared_ptr<Backend> make_cuda_backend() {
    int n = 0;
    const cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n == 0)
        throw std::runtime_error(std::string("no usable CUDA GPU: ") + cudaGetErrorString(err));
    return std::make_shared<CudaBackend>();
}

}  // namespace engine
