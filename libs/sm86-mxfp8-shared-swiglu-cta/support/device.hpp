#pragma once

#include "fixture.hpp"
#include "mxfp8/cuda.hpp"

#include <string>

namespace sample {

inline void cuda_check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(cudaGetErrorName(err)) + " - " +
                                 cudaGetErrorString(err));
}

inline bool select_device() {
    int count = 0;
    const auto err = cudaGetDeviceCount(&count);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        std::printf("CUDA unavailable: %s\n", cudaGetErrorString(err));
        return false;
    }
    cuda_check(err);
    int selected = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, i));
        const int arch = prop.major * 10 + prop.minor;
        if (arch >= 86 && selected == -1) selected = i;
        if (arch == 86) {
            selected = i;
            break;
        }
    }
    if (selected < 0) {
        std::puts("No device compatible with sm_86");
        return false;
    }
    cuda_check(cudaSetDevice(selected));
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, selected));
    std::printf("CUDA device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    const auto status = gpu::check_local_memory();
    require(status != cudaErrorLaunchOutOfResources, "kernel localSizeBytes must be zero");
    cuda_check(status);
    return true;
}

template<class T>
class Buffer {
    T* ptr_ = nullptr;
    std::size_t n_;
public:
    explicit Buffer(std::size_t n) : n_(n) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr_); }

    std::span<T> view() const { return {ptr_, n_}; }
    void upload(std::span<const T> src, cudaStream_t stream) {
        require(src.size() == n_, "upload size mismatch");
        cuda_check(cudaMemcpyAsync(ptr_, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, stream));
    }
};

struct DeviceMatrix {
    Buffer<std::uint8_t> values{elements}, exponents{scales};
    void upload(const MatrixData& w, cudaStream_t stream) {
        values.upload(w.values, stream);
        exponents.upload(w.exponents, stream);
    }
    Matrix view() const { return {values.view(), exponents.view()}; }
};

struct Device {
    DeviceMatrix gate, up, down;
    Buffer<float> x{max_tokens * hidden}, y{max_tokens * hidden};
    Buffer<float> scratch{max_tokens * intermediate};
    cudaStream_t stream{};

    Device() { cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Device() { cudaStreamDestroy(stream); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const Fixture& data) {
        gate.upload(data.gate, stream);
        up.upload(data.up, stream);
        down.upload(data.down, stream);
        x.upload(data.x, stream);
        cuda_check(cudaStreamSynchronize(stream));
    }

    Problem problem(int m) const {
        const auto n = std::size_t(m) * hidden;
        return {m, x.view().first(n), {gate.view(), up.view(), down.view()}, y.view().first(n)};
    }

    void run(const Problem& p, bool fuse) const {
        cuda_check(fuse ? gpu::fused(p, stream)
                        : gpu::two_pass(p, scratch.view().first(workspace_floats(p.tokens)), stream));
    }

    std::span<float> download(Fixture& data, const Problem& p) const {
        cuda_check(cudaMemcpyAsync(data.y.data(), y.view().data(), p.output.size_bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        return std::span{data.y}.first(p.output.size());
    }
};

} // namespace sample
