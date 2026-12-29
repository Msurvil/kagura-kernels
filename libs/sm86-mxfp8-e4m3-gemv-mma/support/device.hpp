// SPDX-License-Identifier: MIT
#pragma once

#include "mxfp8/cuda.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace support {

inline void check(cudaError_t e, const char* call, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s failed (%s)\n", line, call, cudaGetErrorString(e));
        std::exit(1);
    }
}

#define CUDA_CHECK(call) ::support::check((call), #call, __LINE__)

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
    CUDA_CHECK(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        if (prop.major * 10 + prop.minor >= 86) {
            CUDA_CHECK(cudaSetDevice(i));
            std::printf("%s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
            return true;
        }
    }
    return false;
}

template<class T>
class Buffer {
    T* ptr_ = nullptr;

public:
    explicit Buffer(std::size_t size) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), size * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CUDA_CHECK(cudaFree(ptr_)); }
    T* get() const { return ptr_; }

    void upload(const std::vector<T>& data, std::size_t offset = 0) {
        CUDA_CHECK(cudaMemcpy(ptr_ + offset, data.data(), data.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& data, std::size_t offset = 0) const {
        CUDA_CHECK(cudaMemcpy(data.data(), ptr_ + offset, data.size() * sizeof(T),
                              cudaMemcpyDeviceToHost));
    }
};

}  // namespace support
