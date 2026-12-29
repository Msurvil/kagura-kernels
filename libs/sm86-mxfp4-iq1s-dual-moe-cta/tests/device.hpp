#pragma once

#include "fixture.hpp"

#include <dual_moe/cuda.hpp>

namespace gpu {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

inline bool available() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::printf("SKIP %s\n", cudaGetErrorString(status));
        return false;
    }
    check(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp device{};
        check(cudaGetDeviceProperties(&device, i));
        if (device.major * 10 + device.minor < 86) {
            continue;
        }
        check(cudaSetDevice(i));
        cudaFuncAttributes attributes{};
        check(dual_moe::check_kernel(attributes));
        std::printf("%s sm_%d%d, registers=%d localSizeBytes=%zu\n",
                    device.name, device.major, device.minor, attributes.numRegs,
                    attributes.localSizeBytes);
        if (attributes.localSizeBytes != 0) {
            throw std::runtime_error("mixed_gemv uses local memory");
        }
        return true;
    }
    std::puts("SKIP no CUDA device with compute capability >= 8.6");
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
class Buffer {
    T* address = nullptr;

public:
    explicit Buffer(std::size_t count) {
        if (count) {
            check(cudaMalloc(reinterpret_cast<void**>(&address), count * sizeof(T)));
        }
    }
    ~Buffer() { if (address) cudaFree(address); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return address; }
    void upload(const std::vector<T>& host, cudaStream_t stream) {
        if (!host.empty()) {
            check(cudaMemcpyAsync(address, host.data(), host.size() * sizeof(T),
                                  cudaMemcpyHostToDevice, stream));
        }
    }
};

struct DeviceData {
    Buffer<std::uint8_t> mx, iq;
    Buffer<float> input, output;
    Buffer<int> slots;
    dual_moe::Batch batch;

    DeviceData(const fixture::Data& host, cudaStream_t stream)
        : mx(host.mx.size()), iq(host.iq.size()), input(host.input.size()),
          output(host.output.size()), slots(host.slots.size()),
          batch{host.shape, mx.get(), iq.get(), input.get(), output.get(), slots.get()} {
        mx.upload(host.mx, stream);
        iq.upload(host.iq, stream);
        input.upload(host.input, stream);
        slots.upload(host.slots, stream);
        check(cudaStreamSynchronize(stream));
    }

    void verify(fixture::Data& host, cudaStream_t stream) {
        check(cudaMemcpyAsync(host.output.data(), output.get(), host.output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        fixture::check_parity(host, host.oracle());
    }
};

} // namespace gpu
