#pragma once

#include "problem.hpp"
#include <mxfp8/cuda.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace support {

inline void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(cudaGetErrorName(result)) + " - " +
                                 cudaGetErrorString(result));
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::fprintf(stderr, "Skipping CUDA run - %s\n", cudaGetErrorString(status));
        return false;
    }
    check_cuda(status);
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, device));
        if (prop.major * 10 + prop.minor >= 86) {
            check_cuda(cudaSetDevice(device));
            return true;
        }
    }
    std::fprintf(stderr, "Skipping CUDA run - no sm_86 or newer device\n");
    return false;
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check_cuda(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(handle); }
    void wait() const { check_cuda(cudaStreamSynchronize(handle)); }
};

template<class T>
struct Buffer {
    T* data{};
    std::size_t bytes;
    explicit Buffer(std::size_t count) : bytes(count * sizeof(T)) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }

    void upload(std::span<const T> source, cudaStream_t stream) const {
        if (source.size_bytes() != bytes) throw std::logic_error("wrong upload size");
        check_cuda(cudaMemcpyAsync(data, source.data(), bytes, cudaMemcpyHostToDevice, stream));
    }

    std::vector<T> download(const Stream& stream) const {
        std::vector<T> result(bytes / sizeof(T));
        check_cuda(cudaMemcpyAsync(result.data(), data, bytes, cudaMemcpyDeviceToHost, stream.handle));
        stream.wait();
        return result;
    }
};

struct DeviceProblem {
    mxfp8::Shape shape;
    Buffer<mxfp8::Byte> weights, scales;
    Buffer<float> x, y, residual;

    DeviceProblem(const Problem& p, const Stream& stream)
        : shape(p.shape), weights(p.weights.size()), scales(p.scales.size()),
          x(p.x.size()), y(p.y.size()), residual(p.residual.size()) {
        weights.upload(p.weights, stream.handle);
        scales.upload(p.scales, stream.handle);
        x.upload(p.x, stream.handle);
        residual.upload(p.residual, stream.handle);
    }

    void run(const Stream& stream, bool fused = false) const {
        check_cuda(mxfp8::launch(shape, weights.data, scales.data, x.data, y.data,
                                 fused ? residual.data : nullptr, stream.handle));
    }
};

} // namespace support
