// SPDX-License-Identifier: MIT
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace gpu {

inline void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::cout << "Skipping CUDA: " << cudaGetErrorString(status) << '\n';
        return false;
    }
    check(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, i));
        if (props.major * 10 + props.minor >= 86) {
            check(cudaSetDevice(i));
            std::cout << "CUDA device: " << props.name << '\n';
            return true;
        }
    }
    std::cout << "Skipping CUDA: no sm_86 or newer device\n";
    return false;
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

} // namespace gpu
