// SPDX-License-Identifier: MIT
#pragma once

#include <mhc/cuda.hpp>

#include "data.hpp"

namespace sample::gpu {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
    check(status);
    for (int i = 0; i < count; ++i) {
        int major = 0, minor = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i));
        check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, i));
        if (10 * major + minor >= 86) {
            check(cudaSetDevice(i));
            return true;
        }
    }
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
    T* p = nullptr;
    std::size_t bytes;

    explicit Buffer(std::size_t count) : bytes(count * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), bytes));
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const T* src, cudaStream_t s) const {
        check(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, s));
    }
    void download(T* dst, cudaStream_t s) const {
        check(cudaMemcpyAsync(dst, p, bytes, cudaMemcpyDeviceToHost, s));
    }
};

struct Workspace {
    Stream stream;
    Buffer<BF> x, weight, branch, normalized, y;
    Buffer<mhc::Matrix<float>> matrix{1};
    Buffer<float> scratch;

    explicit Workspace(const Data<BF>& d)
        : x(d.x.size()), weight(d.weight.size()), branch(d.branch.size()),
          normalized(d.branch.size()), y(d.x.size()), scratch(d.x.size()) {
        x.upload(d.x.data(), stream.handle);
        weight.upload(d.weight.data(), stream.handle);
        branch.upload(d.branch.data(), stream.handle);
    }

    // The benchmark feeds the normalized vector directly into the branch
    // and updates x in place. Parity tests use a distinct branch and output.
    void layer(const Data<BF>& d, bool fused, bool chained) const {
        const mhc::Pre<BF> pre{x.p, weight.p, normalized.p, matrix.p};
        const mhc::Post<BF> post{x.p, chained ? normalized.p : branch.p,
                                 chained ? x.p : y.p, matrix.p};
        const auto s = stream.handle;
        if (fused) {
            check(mhc::cuda::mhc_sinkhorn_pre_rmsnorm(d.config, d.layer, pre, s));
            check(mhc::cuda::mhc_post_expand_residual(d.config, d.layer, post, s));
        } else {
            check(mhc::cuda::split_pre(d.config, d.layer, pre, scratch.p, s));
            check(mhc::cuda::split_post(d.config, d.layer, post, scratch.p, s));
        }
    }

    void read(Result<BF>& out) const {
        matrix.download(&out.matrix, stream.handle);
        normalized.download(out.norm.data(), stream.handle);
        y.download(out.y.data(), stream.handle);
        check(cudaStreamSynchronize(stream.handle));
    }
};

}  // namespace sample::gpu
