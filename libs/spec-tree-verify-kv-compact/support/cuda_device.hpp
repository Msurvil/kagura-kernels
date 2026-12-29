#pragma once

#include "spec_tree_kv/cuda.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

inline void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::puts("SKIP - CUDA device or driver unavailable");
        return false;
    }
    cuda_check(status);
    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, i));
        if (10 * prop.major + prop.minor >= 86) {
            chosen = i;
            if (std::strstr(prop.name, "3090")) {
                break;
            }
        }
    }
    if (chosen < 0) {
        std::puts("SKIP - device with compute capability 8.6 or higher required");
        return false;
    }
    cuda_check(cudaSetDevice(chosen));
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, chosen));
    std::size_t bytes = 0;
    cuda_check(spec_tree_kv::compact_kv_local_bytes(bytes));
    std::printf("%s, sm_%d%d, lmem = %zu bytes/thread\n", prop.name, prop.major, prop.minor, bytes);
    if (bytes != 0) {
        std::fputs("Unexpected local memory in compaction kernel\n", stderr);
        std::exit(1);
    }
    return true;
}
