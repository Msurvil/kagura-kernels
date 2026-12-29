// SPDX-License-Identifier: MIT
#pragma once
#include "dual_format_moe.cuh"
#include "workload.hpp"
#include <algorithm>
#include <cstdio>

namespace workload {
inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw result;
}

inline bool select_gpu() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
    check(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, i));
        if (prop.major * 10 + prop.minor >= 86) {
            check(cudaSetDevice(i));
            return true;
        }
    }
    return false;
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template<class T, bool Pinned = false>
struct Storage {
    T* ptr = nullptr;
    explicit Storage(std::size_t count) {
        if (!count) return;
        if constexpr (Pinned) check(cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
        else check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
    }
    ~Storage() {
        if (!ptr) return;
        if constexpr (Pinned) cudaFreeHost(ptr);
        else cudaFree(ptr);
    }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};

// Allocation, upload and result verification all live outside capture/timing.
struct DeviceCase {
    Stream queue;
    cudaStream_t stream;
    Storage<std::byte> core, dynamic;
    Storage<float> input, output;
    Storage<std::uint32_t> slots;
    Storage<std::uint32_t, true> pinned;
    DeviceBuffers buffers;

    explicit DeviceCase(const Data& data)
        : stream(queue.value), core(data.core.size()), dynamic(data.dynamic.size()),
          input(data.input.size()), output(data.output.size()), slots(data.slots.size()),
          pinned(data.slots.size()), buffers{core.ptr, dynamic.ptr, input.ptr, slots.ptr, output.ptr} {
        if (core.ptr) check(cudaMemcpyAsync(core.ptr, data.core.data(), data.core.size(),
                                            cudaMemcpyHostToDevice, stream));
        if (dynamic.ptr) check(cudaMemcpyAsync(dynamic.ptr, data.dynamic.data(), data.dynamic.size(),
                                               cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(input.ptr, data.input.data(), data.input.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }

    std::span<const std::uint32_t> stage(const Data& data) {
        std::copy(data.slots.begin(), data.slots.end(), pinned.ptr);
        return {pinned.ptr, data.slots.size()};
    }

    void direct(const Data& data) {
        const auto ids = stage(data);
        check(cudaMemcpyAsync(slots.ptr, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, stream));
        check(launch_dual_moe(data.p, buffers, stream));
    }

    void read(Data& data) {
        check(cudaMemcpyAsync(data.output.data(), output.ptr, data.output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
};

inline int report_error(cudaError_t error) {
    std::fprintf(stderr, "CUDA error %d (%s)\n", static_cast<int>(error), cudaGetErrorString(error));
    return 1;
}
} // namespace workload
