#include "weights.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace engine {

namespace {

// Walks forward through the mapped header, checking bounds on every read.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}

    // REVIEW(pointers): Why memcpy and not `*(const T*)(base_ + pos_)`?
    // The header is packed with no padding, so a uint64_t may sit at an
    // address that is not a multiple of 8. Dereferencing a misaligned pointer
    // is undefined behaviour in C++. memcpy of a fixed small size compiles to
    // the same single load instruction, with none of the risk.
    template <typename T>
    T read() {
        require(sizeof(T));
        T value;
        std::memcpy(&value, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return value;
    }

    std::string read_string(size_t len) {
        require(len);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), len);
        pos_ += len;
        return s;
    }

    void read_bytes(void* out, size_t len) {
        require(len);
        std::memcpy(out, base_ + pos_, len);
        pos_ += len;
    }

private:
    void require(size_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("weight file is truncated");
    }
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

}  // namespace

uint64_t TensorView::num_elements() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

const float* TensorView::f32() const {
    if (dtype != DType::F32) throw std::runtime_error("tensor is not float32");
    return static_cast<const float*>(data);
}

uint64_t tensor_bytes(DType t, const std::vector<uint64_t>& shape) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    switch (t) {
        case DType::F32:
        case DType::I32: return n * 4;
        case DType::F16: return n * 2;
        case DType::Q8_0:
        case DType::Q4_0:
            if (shape.empty() || shape.back() % kQ8Block != 0)
                throw std::runtime_error("Q8_0/Q4_0 rows must be a multiple of 32 values");
            return n / kQ8Block * (t == DType::Q8_0 ? sizeof(BlockQ8_0) : sizeof(BlockQ4_0));
    }
    throw std::runtime_error("unknown dtype");
}

const BlockQ4_0* TensorView::q4_0() const {
    if (dtype != DType::Q4_0) throw std::runtime_error("tensor is not Q4_0");
    return static_cast<const BlockQ4_0*>(data);
}

const BlockQ8_0* TensorView::q8_0() const {
    if (dtype != DType::Q8_0) throw std::runtime_error("tensor is not Q8_0");
    return static_cast<const BlockQ8_0*>(data);
}

const uint16_t* TensorView::f16() const {
    if (dtype != DType::F16) throw std::runtime_error("tensor is not float16");
    return static_cast<const uint16_t*>(data);
}

const int32_t* TensorView::i32() const {
    if (dtype != DType::I32) throw std::runtime_error("tensor is not int32");
    return static_cast<const int32_t*>(data);
}

WeightFile::WeightFile(const std::string& path) {
    // REVIEW(mmap): open() gives a file descriptor, fstat() its size, and
    // mmap() asks the OS to make the file's bytes appear as ordinary memory.
    // Nothing is read from disk here. Pages load on first access (a "page
    // fault"). PROT_READ + MAP_PRIVATE means read-only: writing through this
    // pointer would crash, which is what we want for weights.
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("cannot stat " + path);
    }
    map_size_ = static_cast<size_t>(st.st_size);
    map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);  // the mapping stays valid after the descriptor is closed
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        throw std::runtime_error("cannot mmap " + path);
    }

    try {
        const auto* base = static_cast<const uint8_t*>(map_);
        Cursor cur(base, map_size_);

        if (cur.read_string(4) != "IENG") throw std::runtime_error("not an engine weight file");
        if (cur.read<uint32_t>() != 1) throw std::runtime_error("unsupported file version");

        uint32_t config_len = cur.read<uint32_t>();
        if (config_len == sizeof(ModelConfig)) {
            cur.read_bytes(&config_, sizeof(ModelConfig));
            has_config_ = true;
        } else if (config_len != 0) {
            throw std::runtime_error("config block has unexpected size");
        }

        uint32_t n_tensors = cur.read<uint32_t>();
        for (uint32_t i = 0; i < n_tensors; ++i) {
            std::string name = cur.read_string(cur.read<uint32_t>());
            TensorView t{};
            uint32_t dtype = cur.read<uint32_t>();
            if (dtype > 4) throw std::runtime_error(name + ": unknown dtype");
            t.dtype = static_cast<DType>(dtype);
            uint32_t ndim = cur.read<uint32_t>();
            for (uint32_t d = 0; d < ndim; ++d) t.shape.push_back(cur.read<uint64_t>());
            uint64_t offset = cur.read<uint64_t>();
            t.nbytes = cur.read<uint64_t>();

            if (offset > map_size_ || t.nbytes > map_size_ - offset)
                throw std::runtime_error(name + ": data lies outside the file");
            uint64_t expected = 0;
            try {
                expected = tensor_bytes(t.dtype, t.shape);
            } catch (const std::runtime_error& e) {
                throw std::runtime_error(name + ": " + e.what());
            }
            if (t.nbytes != expected)
                throw std::runtime_error(name + ": size does not match shape");
            if (offset % alignof(float) != 0)
                throw std::runtime_error(name + ": data is misaligned");

            t.data = base + offset;
            names_.push_back(name);
            tensors_.emplace(std::move(name), std::move(t));
        }
    } catch (...) {
        // A constructor that throws never runs its destructor, so clean up here.
        ::munmap(map_, map_size_);
        map_ = nullptr;
        throw;
    }
}

WeightFile::~WeightFile() {
    if (map_) ::munmap(map_, map_size_);
}

const ModelConfig& WeightFile::config() const {
    if (!has_config_) throw std::runtime_error("file has no model config");
    return config_;
}

bool WeightFile::contains(const std::string& name) const {
    return tensors_.count(name) != 0;
}

const TensorView& WeightFile::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("no tensor named " + name);
    return it->second;
}

}  // namespace engine
