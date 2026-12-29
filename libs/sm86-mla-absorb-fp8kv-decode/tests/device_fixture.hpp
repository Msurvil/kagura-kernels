// SPDX-License-Identifier: MIT
#pragma once

#include "fixture.hpp"
#include "mla_fp8/cuda.hpp"

namespace device_fixture {
using namespace fixture;

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
    check_cuda(status);
    for (int device = 0; device < count; ++device) {
        int major = 0, minor = 0;
        check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        if (major * 10 + minor < 86) continue;
        check_cuda(cudaSetDevice(device));
        return true;
    }
    return false;
}

template<class T>
class DeviceArray {
    T* data_ = nullptr;
public:
    explicit DeviceArray(std::size_t n) {
        if (n) check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        if (!v.empty()) upload(v.data(), v.size());
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { if (data_) cudaFree(data_); }
    T* data() const { return data_; }
    void upload(const T* host, std::size_t n) {
        check_cuda(cudaMemcpy(data_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
};

struct DeviceSample {
    Plan p;
    DeviceArray<float> q, rope, cs, ps, work, out;
    DeviceArray<std::uint8_t> c, pe;
    DeviceArray<std::int32_t> indices;
    DeviceArray<Metadata> meta;

    explicit DeviceSample(const Sample& a)
        : p(a.p), q(a.q), rope(a.rope), cs(a.cs), ps(a.ps), work(a.scratch.size()),
          out(a.out.size()), c(a.packed_c), pe(a.packed_pe), indices(a.indices), meta(1) {
        meta.upload(&a.m, 1);
    }

    void run(cudaStream_t stream = nullptr) {
        check_cuda(launch(p, meta.data(), {q.data(), rope.data()},
                          {c.data(), pe.data(), cs.data(), ps.data()}, indices.data(),
                          partition(p, work.data()), out.data(), stream));
    }
    void read(Sample& a) {
        check_cuda(cudaMemcpy(a.out.data(), out.data(), a.out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
};
} // namespace device_fixture
