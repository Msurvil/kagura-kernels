// SPDX-License-Identifier: MIT
#pragma once
#include "data.hpp"

#include <wkv/cuda.hpp>
#include <cuda_runtime.h>

namespace sample {

inline void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice) {
        std::fprintf(stderr, "Skipping CUDA execution: %s\n", cudaGetErrorString(status));
        return false;
    }
    check(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, i));
        if (10 * prop.major + prop.minor >= 86) {
            check(cudaSetDevice(i));
            std::printf("%s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
            return true;
        }
    }
    std::fprintf(stderr, "Skipping CUDA execution: requires sm_86 or newer\n");
    return false;
}

template<class T>
class Buffer {
    T* ptr_{};
    std::size_t count_;
public:
    explicit Buffer(std::size_t n) : count_(n) { check(cudaMalloc(&ptr_, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    std::span<T> view() { return {ptr_, count_}; }
    void upload(std::span<const T> src, cudaStream_t stream) {
        if (src.size() > count_) throw std::runtime_error("device buffer too small");
        check(cudaMemcpyAsync(ptr_, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, stream));
    }
};

struct Device {
    Buffer<std::uint8_t> codes{weight_count + 16}, scales{scale_count};
    Buffer<float> input{max_tokens * input_size}, gate{max_tokens * hidden_size},
                  residual{max_tokens * hidden_size}, output{max_tokens * hidden_size + 1},
                  expanded{weight_count};
    Buffer<unsigned> counter{1};
    cudaStream_t stream{};

    Device() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMemsetAsync(counter.view().data(), 0, sizeof(unsigned), stream));
    }
    ~Device() { cudaStreamDestroy(stream); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const Data& d) {
        codes.upload(d.codes, stream);
        scales.upload(d.scales, stream);
        input.upload(d.input, stream);
        gate.upload(d.gate, stream);
        residual.upload(d.residual, stream);
        check(cudaStreamSynchronize(stream));
    }

    Request view(int m) {
        const auto count = static_cast<std::size_t>(m) * hidden_size;
        return {m, {codes.view().first(weight_count), scales.view()},
                input.view().first(m * input_size), gate.view().first(count),
                residual.view().first(count), output.view().first(count)};
    }

    void clear() {
        check(cudaMemsetAsync(output.view().data(), 0xa5, output.view().size_bytes(), stream));
    }

    void launch(const Request& r, bool split) {
        check(split ? gpu::separate(r, expanded.view(), stream)
                    : gpu::fused(r, counter.view(), stream));
    }

    void compare(std::span<const float> expected) {
        std::vector<float> actual(expected.size() + 1);
        unsigned remaining = 0;
        check(cudaMemcpyAsync(actual.data(), output.view().data(), actual.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(&remaining, counter.view().data(), sizeof(unsigned),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (remaining != 0) throw std::runtime_error("completion counter was not reset");
        if (std::bit_cast<std::uint32_t>(actual.back()) != 0xa5a5a5a5u)
            throw std::runtime_error("output guard overwritten");
        exact(std::span(actual).first(expected.size()), expected);
    }
};

}  // namespace sample
