// SPDX-License-Identifier: MIT
#pragma once

#include "fused_swiglu_moe.cuh"
#include "fixture.hpp"

#include <cstdio>
#include <string>

namespace fixtures {

namespace gpu = fs::gpu;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed with CUDA error " +
                                 std::to_string(int(status)));
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
    check(status, "device count");
    for (int index = 0; index < count; ++index) {
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, index), "device properties");
        if (props.major * 10 + props.minor < 86) continue;
        check(cudaSetDevice(index), "select device");
        std::printf("%s sm_%d%d\n", props.name, props.major, props.minor);
        return true;
    }
    return false;
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void finish() const { check(cudaStreamSynchronize(value), "synchronize stream"); }
};

template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t n) : size_(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), size_ * sizeof(T)), "allocate buffer");
    }
    ~Buffer() { cudaFree(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* get() const { return ptr_; }
    std::span<const T> view() const { return {ptr_, size_}; }
    void upload(const std::vector<T>& host, const Stream& stream) {
        if (host.size() != size_) throw std::runtime_error("upload extent mismatch");
        check(cudaMemcpyAsync(ptr_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice,
                              stream.value), "upload");
    }
    std::vector<T> read(const Stream& stream) const {
        std::vector<T> host(size_);
        check(cudaMemcpyAsync(host.data(), ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost,
                              stream.value), "download");
        stream.finish();
        return host;
    }

private:
    std::size_t size_;
    T* ptr_ = nullptr;
};

template<class Block>
struct DevicePacked {
    Buffer<Block> w13, w2;
    DevicePacked(const Packed<Block>& packed, const Stream& stream)
        : w13(packed.w13.size()), w2(packed.w2.size()) {
        w13.upload(packed.w13, stream);
        w2.upload(packed.w2, stream);
    }
    fs::ExpertView view() const { return fs::bind<Block>(w13.view(), w2.view()); }
};

struct DeviceData {
    Stream stream;
    DevicePacked<fs::BlockIQ2XXS> core;
    DevicePacked<fs::BlockIQ1S> dynamic;
    Buffer<float> x, inter, y;

    DeviceData(fs::Shape s, const Data& data)
        : core(data.core, stream), dynamic(data.dynamic, stream),
          x(s.io_size()), inter(s.inter_size()), y(s.io_size()) {
        x.upload(data.x, stream);
        stream.finish();
    }

    fs::Plan plan(fs::Shape s, Routing r) const { return route(s, core.view(), dynamic.view(), r); }
};

inline void parity(fs::Input expected, fs::Input actual, int width, const char* name) {
    const double cosine = min_cosine(expected, actual, width);
    const double error = relative_error(expected, actual);
    if (!(cosine >= 0.9995 && error < 0.001)) {
        throw std::runtime_error(std::string(name) + " cosine=" + std::to_string(cosine) +
                                 " relative error=" + std::to_string(error));
    }
}

} // namespace fixtures
