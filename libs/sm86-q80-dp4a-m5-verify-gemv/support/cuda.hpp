#pragma once

#include "data.hpp"
#include "q80/cuda.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace sample {

inline void check_cuda(cudaError_t status, const char* expr, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s failed: %s\n", line, expr, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA_CHECK(expr) ::sample::check_cuda((expr), #expr, __LINE__)

inline void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

inline bool select_gpu() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::printf("Skipping GPU execution: %s\n", cudaGetErrorString(status));
        return false;
    }
    CUDA_CHECK(status);
    int selected = -1;
    cudaDeviceProp prop{};
    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        const int capability = 10 * prop.major + prop.minor;
        if (capability >= 86) selected = i;
        if (capability == 86) break;
    }
    if (selected < 0) {
        std::puts("Skipping GPU execution: requires compute capability >= 8.6");
        return false;
    }
    CUDA_CHECK(cudaSetDevice(selected));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, selected));
    std::printf("%s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    return true;
}

inline constexpr q80::LoadPolicy policies[] = {q80::LoadPolicy::cached, q80::LoadPolicy::streaming};

inline void check_resources() {
    for (int m = 1; m <= 8; ++m) {
        for (auto policy : policies) {
            cudaFuncAttributes a{};
            CUDA_CHECK(q80::attributes(m, policy, &a));
            std::printf("M=%d %-9s regs=%d local=%zu bytes\n", m,
                        policy == q80::LoadPolicy::cached ? "cached" : "streaming",
                        a.numRegs, a.localSizeBytes);
            require(a.localSizeBytes == 0, "Kernel uses local memory");
        }
    }
}

template<class T>
struct Buffer {
    T* data{};
    explicit Buffer(std::size_t count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    ~Buffer() { CUDA_CHECK(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(std::span<const T> src, cudaStream_t stream) const {
        CUDA_CHECK(cudaMemcpyAsync(data, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, stream));
    }

    void download(std::span<T> dst, cudaStream_t stream) const {
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), data, dst.size_bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

inline void compare(std::span<const float> actual, std::span<const float> expected,
                    q80::Shape shape, q80::LoadPolicy policy) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto got = std::bit_cast<std::uint32_t>(actual[i]);
        const auto want = std::bit_cast<std::uint32_t>(expected[i]);
        if (got != want) {
            std::fprintf(stderr, "M=%d N=%d K=%d %s output[%zu]: 0x%08x, expected 0x%08x\n",
                         shape.m, shape.n, shape.k,
                         policy == q80::LoadPolicy::cached ? "cached" : "streaming", i,
                         static_cast<unsigned>(got), static_cast<unsigned>(want));
            std::exit(1);
        }
    }
}

} // namespace sample
