// SPDX-License-Identifier: MIT
#pragma once

#include "fixture.hpp"
#include "router_fused/cuda.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace fixture {

inline void check(cudaError_t result, const char* operation, int line) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s failed (%s)\n", line, operation, cudaGetErrorString(result));
        std::exit(1);
    }
}

#define CUDA_CHECK(call) ::fixture::check((call), #call, __LINE__)

inline void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

inline bool available() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        std::puts("No CUDA device or compatible driver");
        return false;
    }
    CUDA_CHECK(status);
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (!prop.canMapHostMemory || prop.major * 10 + prop.minor < 86) {
        std::puts("Requires mapped memory support and sm_86 or later");
        return false;
    }
    cudaFuncAttributes attributes{};
    CUDA_CHECK(rf::kernel_attributes(attributes));
    std::printf("%s, sm_%d%d, fused registers/thread %d, local bytes/thread %zu\n",
                prop.name, prop.major, prop.minor, attributes.numRegs, attributes.localSizeBytes);
    require(attributes.localSizeBytes == 0, "Fused kernel uses local memory");
    return true;
}

template <class T>
T* device_buffer(std::size_t count) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    return static_cast<T*>(p);
}

struct Gpu {
    cudaStream_t stream{};
    rf::Mailbox* host{};
    rf::Mailbox* mapped{};
    rf::DeviceState* state = device_buffer<rf::DeviceState>(1);
    float* x = device_buffer<float>(rf::max_tokens * rf::hidden);
    float* current = device_buffer<float>(rf::max_experts * rf::hidden);
    float* peek = device_buffer<float>(rf::max_experts * rf::hidden);
    float* bias = device_buffer<float>(rf::max_experts);
    float* peek_bias = device_buffer<float>(rf::max_experts);

    explicit Gpu(const Data& data) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        void* storage = nullptr;
        CUDA_CHECK(cudaHostAlloc(&storage, sizeof(rf::Mailbox), cudaHostAllocMapped));
        host = ::new (storage) rf::Mailbox{};
        void* alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&alias, storage, 0));
        mapped = static_cast<rf::Mailbox*>(alias);
        CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), stream));
        upload(data);
    }

    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    ~Gpu() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFreeHost(host));
        CUDA_CHECK(cudaFree(state));
        for (float* p : {x, current, peek, bias, peek_bias}) {
            CUDA_CHECK(cudaFree(p));
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    void upload(const Data& data) const {
        const auto copy = [this](float* dst, const auto& src) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), sizeof(float) * src.size(),
                                       cudaMemcpyHostToDevice, stream));
        };
        copy(x, data.x);
        copy(current, data.current);
        copy(peek, data.peek);
        copy(bias, data.bias);
        copy(peek_bias, data.peek_bias);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    rf::Request device_request(rf::Request r) const {
        r.inputs = x;
        r.current.matrix = current;
        r.peek.matrix = peek;
        r.current.correction_bias = r.current.correction_bias ? bias : nullptr;
        r.peek.correction_bias = r.peek.correction_bias ? peek_bias : nullptr;
        return r;
    }
};

inline void compare(const rf::Request& r, const rf::Mailbox& expected, const rf::Mailbox& got) {
    for (int i = 0; i < r.tokens * (rf::current_k + r.k_peek); ++i) {
        const auto a = expected.routes[i];
        const auto b = got.routes[i];
        if (a.expert_id != b.expert_id || !(std::fabs(a.weight - b.weight) < 1e-4f)) {
            std::fprintf(stderr, "M=%d E=%d Kpeek=%d slot %d: expected (%u, %.9g), got (%u, %.9g)\n",
                         r.tokens, r.experts, r.k_peek, i, static_cast<unsigned>(a.expert_id),
                         a.weight, static_cast<unsigned>(b.expert_id), b.weight);
            std::exit(1);
        }
    }
}

}  // namespace fixture
