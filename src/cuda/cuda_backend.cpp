#include "cuda_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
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
    // Keeps at most `max_idle` bytes of freed memory for reuse.
    Pool(cudaStream_t stream, size_t max_idle) : stream_(stream), max_idle_(max_idle) {}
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
        if (idle_bytes_ + bytes > max_idle_) {
            cudaFree(p);  // waits for the GPU to finish with it
            return;
        }
        idle_.emplace(bytes, p);
        idle_bytes_ += bytes;
    }

private:
    static size_t round_up(size_t b) { return (b + 4095) / 4096 * 4096; }

    void release_idle() {
        const std::lock_guard<std::mutex> lock(mutex_);
        cudaStreamSynchronize(stream_);
        for (const auto& [bytes, p] : idle_) cudaFree(p);
        idle_.clear();
        idle_bytes_ = 0;
    }

    cudaStream_t stream_;
    const size_t max_idle_;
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
        pool = std::make_unique<Pool>(stream, size_t{512} << 20);
    }
    ~Device() {
        pool.reset();
        cudaStreamDestroy(stream);
    }
};

// The contents of a StepInputs in GPU memory, in one allocation.
struct GpuStep {
    std::shared_ptr<void> storage;
    size_t bytes = 0;
    cuda::StepPtrs ptrs{};
};

// REVIEW(cuda-graphs): Launching a kernel costs the CPU and driver about 10
// microseconds here, and one token takes about 500 launches: 5 ms of overhead,
// more than the math itself on a small model. A CUDA graph is a recording of
// launches with their arguments; replaying it is ONE call, and the GPU then
// starts kernel after kernel by itself (about 1.5 microseconds each).
//
// The catch: arguments are frozen in the recording. So everything that differs
// between steps (token ids, positions, whose cache) is not an argument: it is
// read from a GpuStep whose ADDRESS never changes, and only its contents are
// overwritten before each replay. One recording then serves every sequence.
//
// The temporary tensors of the recording are frozen too: each replay writes to
// the same addresses. So they come from a pool of the recording's own, where
// nothing else can be given the same memory.
struct Recording {
    std::shared_ptr<Device> dev;
    std::shared_ptr<Pool> pool;
    GpuStep step;
    Tensor result;
    cudaGraphExec_t exec = nullptr;
    ~Recording() {
        if (!exec) return;
        cudaStreamSynchronize(dev->stream);
        cudaGraphExecDestroy(exec);
    }
};

// One model's recordings, by (number of items, longest context they allow).
struct Recordings {
    std::mutex mutex;  // held for a whole step: a recording has one set of temporaries
    std::map<std::pair<size_t, int>, std::unique_ptr<Recording>> all;
};

// While this thread is recording, launches go to a separate stream that only
// collects them, and memory comes from the recording's pool. Being per thread,
// this leaves other threads (which may be creating KV caches) alone.
struct Redirect {
    cudaStream_t stream;
    std::shared_ptr<Pool> pool;
};
thread_local const Redirect* t_redirect = nullptr;

// The step this thread is running, already in GPU memory.
struct CurrentStep {
    const StepInputs* inputs;
    const GpuStep* gpu;
};
thread_local const CurrentStep* t_step = nullptr;

// Sets a thread-local pointer for a scope, also if an exception leaves it.
template <typename T>
class Scoped {
public:
    Scoped(const T*& slot, const T* value) : slot_(slot), old_(slot) { slot = value; }
    ~Scoped() { slot_ = old_; }
    Scoped(const Scoped&) = delete;
    Scoped& operator=(const Scoped&) = delete;

private:
    const T*& slot_;
    const T* old_;
};

std::shared_ptr<void> allocate(const std::shared_ptr<Device>& dev, size_t bytes) {
    if (bytes == 0) bytes = 1;
    if (t_redirect) {
        const std::shared_ptr<Pool> pool = t_redirect->pool;
        return std::shared_ptr<void>(pool->get(bytes), [pool, bytes](void* q) { pool->put(q, bytes); });
    }
    return std::shared_ptr<void>(dev->pool->get(bytes),
                                 [dev, bytes](void* q) { dev->pool->put(q, bytes); });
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

    std::shared_ptr<void> new_recordings() override { return std::make_shared<Recordings>(); }

    Matrix run_step(const StepInputs& in, void* recordings,
                    const std::function<Tensor()>& body) override {
        if (!recordings) {
            const GpuStep gpu = upload_step(in);
            const CurrentStep current{&in, &gpu};
            const Scoped<CurrentStep> scope(t_step, &current);
            return download(body());
        }
        Recordings& recs = *static_cast<Recordings*>(recordings);
        const std::lock_guard<std::mutex> lock(recs.mutex);
        std::unique_ptr<Recording>& rec = recs.all[{in.items.size(), context_limit(in)}];
        if (!rec) rec = record(in, body);
        else write_step(in, rec->step);
        check(cudaGraphLaunch(rec->exec, dev_->stream), "replaying a step");
        return download(rec->result);
    }

    Tensor embed(const Weight& W, const StepInputs& in, size_t cols) override {
        GpuStep own;
        const int32_t* ids = step(in, own).ids;
        Tensor out = alloc(in.ids.size(), cols);
        if (W.ref.dtype == DType::F16)
            cuda::embed(W.ref.f16(), ids, out.data, int(out.rows), int(cols), stream());
        else
            cuda::embed(W.ref.f32(), ids, out.data, int(out.rows), int(cols), stream());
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
        if (W.ref.dtype == DType::F16 && x.rows >= kTensorCoreRows && x.cols % 16 == 0 && out % 16 == 0) {
            const std::shared_ptr<void> scratch =
                allocate(dev_, cuda::tensor_core_scratch_bytes(int(x.rows), int(x.cols)));
            cuda::linear_tensor_cores(x.data, W.ref.f16(), y.data, scratch.get(), int(x.rows),
                                      int(x.cols), int(out), stream());
        } else if (W.ref.dtype == DType::F16)
            cuda::linear(x.data, W.ref.f16(), y.data, int(x.rows), int(x.cols), int(out), stream());
        else
            cuda::linear(x.data, W.ref.f32(), y.data, int(x.rows), int(x.cols), int(out), stream());
        return y;
    }

    void rope(Tensor& x, size_t head_dim, const StepInputs& in, const Tensor& inv_freq) override {
        GpuStep own;
        cuda::rope(x.data, step(in, own).positions, inv_freq.data, int(x.rows), int(x.cols),
                   int(head_dim), stream());
    }

    Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, const StepInputs& in,
                     size_t layer, const AttentionShape& shape) override {
        GpuStep own;
        const cuda::StepPtrs& s = step(in, own);
        Tensor out = alloc(q.rows, q.cols);
        cuda::AttentionArgs a;
        a.q = q.data;
        a.k = k.data;
        a.v = v.data;
        a.out = out.data;
        a.positions = s.positions;
        a.item = s.item;
        a.caches = s.caches + layer * in.items.size();
        a.rows = int(q.rows);
        a.n_heads = int(shape.n_heads);
        a.n_kv_heads = int(shape.n_kv_heads);
        a.head_dim = int(shape.head_dim);
        cuda::attention(a, context_limit(in), stream());
        return out;
    }

private:
    // From this many tokens on, the tensor-core kernel is used.
    static constexpr size_t kTensorCoreRows = 9;

    cudaStream_t stream() const { return t_redirect ? t_redirect->stream : dev_->stream; }

    // The source may be reused as soon as this returns: ordinary ("pageable")
    // memory is first copied to a staging buffer owned by the driver.
    void copy_in(void* dst, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream()),
              "copying to the GPU");
    }

    // The longest context in this step, rounded up to 1024, 2048, 4096, ...: it
    // decides how much shared memory attention asks for, which is frozen in a
    // recording. Rounding means a growing sequence needs a new one only rarely.
    // Steps with prompts are never recorded, so they get exactly what they need.
    static int context_limit(const StepInputs& in) {
        size_t longest = 0, limit = 1024;
        bool prompt = false;
        for (const StepInputs::Item& i : in.items) {
            longest = std::max(longest, i.start + i.n);
            prompt |= i.n > 1;
        }
        if (prompt) return int(longest);
        while (limit < longest) limit *= 2;
        return int(limit);
    }

    // Lays the step's numbers out in one block of memory and queues its copy to
    // `g`, which must have been made for the same numbers of rows and caches.
    void write_step(const StepInputs& in, const GpuStep& g) {
        const size_t rows = in.ids.size();
        std::vector<unsigned char> block(g.bytes);
        std::vector<cuda::CachePtr> caches;
        for (const StepInputs::Cache& c : in.caches) caches.push_back({c.k.data, c.v.data});
        std::vector<int32_t> item(rows);
        for (size_t b = 0; b < in.items.size(); ++b)
            std::fill_n(item.begin() + std::ptrdiff_t(in.items[b].row), in.items[b].n, int32_t(b));
        unsigned char* p = block.data();
        auto put = [&](const void* src, size_t n) { std::memcpy(p, src, n); p += n; };
        put(caches.data(), caches.size() * sizeof(cuda::CachePtr));  // first: needs 8-byte alignment
        put(in.ids.data(), rows * sizeof(int32_t));
        put(in.positions.data(), rows * sizeof(int32_t));
        put(item.data(), rows * sizeof(int32_t));
        check(cudaMemcpyAsync(g.storage.get(), block.data(), g.bytes, cudaMemcpyHostToDevice, dev_->stream),
              "copying a step to the GPU");
    }

    GpuStep upload_step(const StepInputs& in) {
        const size_t rows = in.ids.size();
        const size_t cache_bytes = in.caches.size() * sizeof(cuda::CachePtr);
        GpuStep g;
        g.bytes = cache_bytes + 3 * rows * sizeof(int32_t);
        g.storage = allocate(dev_, g.bytes);
        g.ptrs.caches = static_cast<const cuda::CachePtr*>(g.storage.get());
        g.ptrs.ids = reinterpret_cast<const int32_t*>(static_cast<const char*>(g.storage.get()) + cache_bytes);
        g.ptrs.positions = g.ptrs.ids + rows;
        g.ptrs.item = g.ptrs.positions + rows;
        write_step(in, g);
        return g;
    }

    // The step in GPU memory: the one run_step() put there, or for an operation
    // called on its own (tests) a copy made now, into `own`.
    const cuda::StepPtrs& step(const StepInputs& in, GpuStep& own) {
        if (t_step && t_step->inputs == &in) return t_step->gpu->ptrs;
        own = upload_step(in);
        return own.ptrs;
    }

    std::unique_ptr<Recording> record(const StepInputs& in, const std::function<Tensor()>& body) {
        auto rec = std::make_unique<Recording>();
        rec->dev = dev_;
        rec->pool = std::make_shared<Pool>(dev_->stream, SIZE_MAX);  // never frees while recorded
        rec->step = upload_step(in);
        cudaStream_t collect = nullptr;
        check(cudaStreamCreate(&collect), "creating a stream");
        const std::shared_ptr<void> destroy(nullptr, [&](void*) { cudaStreamDestroy(collect); });

        const Redirect redirect{collect, rec->pool};
        const CurrentStep current{&in, &rec->step};
        // "Relaxed" permits cudaMalloc while recording: the recording's pool
        // allocates its temporaries on the way, and those are its own.
        check(cudaStreamBeginCapture(collect, cudaStreamCaptureModeRelaxed), "recording a step");
        cudaGraph_t graph = nullptr;
        try {
            const Scoped<Redirect> r(t_redirect, &redirect);
            const Scoped<CurrentStep> s(t_step, &current);
            rec->result = body();
        } catch (...) {
            cudaStreamEndCapture(collect, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(collect, &graph), "recording a step");
        const cudaError_t err = cudaGraphInstantiate(&rec->exec, graph, 0);
        cudaGraphDestroy(graph);
        check(err, "preparing a recorded step");
        return rec;
    }

    std::shared_ptr<Device> dev_;
    std::string name_;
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
