#pragma once

#include "fixture.hpp"
#include <mxqkv/cuda.hpp>

namespace test {

inline void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s (%s)\n", operation, cudaGetErrorName(result),
                     cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice) {
        std::printf("CUDA unavailable: %s\n", cudaGetErrorString(status));
        return false;
    }
    check(status, "device count");
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp info{};
        check(cudaGetDeviceProperties(&info, i), "device properties");
        if (10 * info.major + info.minor >= 86) {
            check(cudaSetDevice(i), "select device");
            std::printf("%s (sm_%d%d)\n", info.name, info.major, info.minor);
            check(mxqkv::check_kernels(), "cudaFuncGetAttributes / localSizeBytes == 0");
            std::puts("All M=1..8 kernels have zero local memory");
            return true;
        }
    }
    std::puts("No device supporting sm_86 or later");
    return false;
}

template<class T>
struct Buffer {
    std::span<T> data;
    explicit Buffer(std::size_t count) {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, count * sizeof(T)), "allocate device buffer");
        data = {static_cast<T*>(ptr), count};
    }
    ~Buffer() { check(cudaFree(data.data()), "free device buffer"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(std::span<const T> src, cudaStream_t stream) const {
        require(src.size() <= data.size(), "device upload size");
        check(cudaMemcpyAsync(data.data(), src.data(), src.size_bytes(),
                              cudaMemcpyHostToDevice, stream), "upload");
    }
    void download(std::span<T> dst, cudaStream_t stream) const {
        require(dst.size() <= data.size(), "device download size");
        check(cudaMemcpyAsync(dst.data(), data.data(), dst.size_bytes(),
                              cudaMemcpyDeviceToHost, stream), "download");
    }
};

struct Device {
    // Extra elements permit misalignment tests without creating invalid spans.
    Buffer<std::uint8_t> values{mxqkv::value_count + 1}, scales{mxqkv::scale_count};
    Buffer<float> x{mxqkv::max_m * mxqkv::k + 1}, q{mxqkv::max_m * mxqkv::nq},
                  key{mxqkv::max_m * mxqkv::nkv}, v{mxqkv::max_m * mxqkv::nkv};
    cudaStream_t stream{};

    explicit Device(const Inputs& in) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        upload(in);
    }
    ~Device() { check(cudaStreamDestroy(stream), "destroy stream"); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const Inputs& in) const {
        values.upload(in.values, stream);
        scales.upload(in.scales, stream);
        x.upload(in.x, stream);
    }
    mxqkv::Gemv problem(int m) const {
        return {m, values.data, scales.data, x.data, q.data, key.data, v.data};
    }
    void poison() const {
        for (const auto span : {q.data, key.data, v.data}) {
            check(cudaMemsetAsync(span.data(), 0xff, span.size_bytes(), stream), "poison output");
        }
    }
    Outputs read(int m) const {
        Outputs out(m);
        q.download(out.q, stream);
        key.download(out.key, stream);
        v.download(out.v, stream);
        check(cudaStreamSynchronize(stream), "synchronize");
        return out;
    }
};

} // namespace test
