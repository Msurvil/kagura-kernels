// SPDX-License-Identifier: MIT
#pragma once

#include "data.hpp"
#include <mxfp8/cuda.hpp>

#include <iostream>

namespace test {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::cout << "Skipping CUDA runtime check: " << cudaGetErrorString(status) << '\n';
        return false;
    }
    check(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, i));
        if (prop.major * 10 + prop.minor >= 86) {
            check(cudaSetDevice(i));
            std::cout << "Device " << i << "  " << prop.name << '\n';
            return true;
        }
    }
    std::cout << "Skipping CUDA runtime check: requires compute capability >= 8.6\n";
    return false;
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template<class T>
struct Buffer {
    T* ptr{};
    std::size_t count;

    explicit Buffer(std::size_t n) : count(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const std::vector<T>& host, cudaStream_t stream) {
        check(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
};

struct DeviceData {
    Stream stream;
    Buffer<std::uint8_t> wa, sa, wb, sb;
    Buffer<float> xa, xb, residual, y, scratch;
    mxfp8::Problem p;

    explicit DeviceData(const Data& d)
        : wa(d.a.w.size()), sa(d.a.scales.size()), wb(d.b.w.size()), sb(d.b.scales.size()),
          xa(d.a.x.size()), xb(d.b.x.size()), residual(d.residual.size()),
          y(d.y.size()), scratch(d.scratch.size()),
          p{d.shape, {wa.ptr, sa.ptr, xa.ptr}, {wb.ptr, sb.ptr, xb.ptr}, residual.ptr, y.ptr} {
        wa.upload(d.a.w, stream.handle);
        sa.upload(d.a.scales, stream.handle);
        wb.upload(d.b.w, stream.handle);
        sb.upload(d.b.scales, stream.handle);
        xa.upload(d.a.x, stream.handle);
        xb.upload(d.b.x, stream.handle);
        residual.upload(d.residual, stream.handle);
        check(cudaStreamSynchronize(stream.handle));
    }

    void launch(bool fused) const {
        check(fused ? mxfp8::fused_cuda(p, stream.handle)
                    : mxfp8::unfused_cuda(p, scratch.ptr, scratch.count, stream.handle));
    }

    std::vector<float> download() const {
        std::vector<float> result(mxfp8::workspace_floats(p.shape) / 2);
        check(cudaMemcpyAsync(result.data(), p.y, result.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream.handle));
        check(cudaStreamSynchronize(stream.handle));
        return result;
    }
};

} // namespace test
