// SPDX-License-Identifier: MIT
#include "storage.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace kv_vmm {
bool cuda_available() noexcept;
namespace {

void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    throw std::runtime_error(text ? text : "CUDA driver error");
}

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Every FP8 page has 16 tokens and two equal-width planes, so even odd
// widths give whole, aligned 16-byte vectors. No per-thread local buffers.
template<bool Exchange>
__global__ void move_fp8(uint4* __restrict__ dst, uint4* __restrict__ src, std::size_t count) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const uint4 incoming = src[i];
        if constexpr (Exchange) src[i] = dst[i];
        dst[i] = incoming;
    }
}

// Cache calls may come from different host threads.
struct Current {
    explicit Current(CUcontext ctx) { check(cuCtxPushCurrent(ctx)); }
    ~Current() {
        CUcontext popped;
        cuCtxPopCurrent(&popped);
    }
};

class CudaStorage final : public detail::Storage {
    CUcontext context_ = nullptr;
    CUmemAllocationProp prop_{};
    CUdeviceptr base_ = 0;
    std::size_t granularity_ = 0;
    std::size_t slab_ = 0;
    std::size_t reserved_ = 0;
    std::size_t mapped_ = 0;

public:
    CudaStorage() {
        if (!cuda_available()) throw std::runtime_error("requires sm_86 or newer and CUDA VMM");
        check(cudaFree(nullptr)); // Initialize the runtime's current context.
        check(cuCtxGetCurrent(&context_));
        CUdevice device;
        check(cuCtxGetDevice(&device));
        prop_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop_.location.id = device;
        check(cuMemGetAllocationGranularity(&granularity_, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        cudaFuncAttributes copy{}, exchange{};
        check(cudaFuncGetAttributes(&copy, move_fp8<false>));
        check(cudaFuncGetAttributes(&exchange, move_fp8<true>));
        if (copy.localSizeBytes || exchange.localSizeBytes) {
            throw std::runtime_error("FP8 compaction kernel uses local memory");
        }
    }

    ~CudaStorage() override {
        if (!reserved_ || cuCtxPushCurrent(context_) != CUDA_SUCCESS) return;
        while (mapped_) {
            mapped_ -= slab_;
            cuMemUnmap(base_ + mapped_, slab_);
        }
        cuMemAddressFree(base_, reserved_);
        CUcontext popped;
        cuCtxPopCurrent(&popped);
    }

    std::size_t granularity() const override { return granularity_; }

    void reserve(std::size_t slab_bytes, std::size_t slabs) override {
        slab_ = slab_bytes;
        if (slabs) {
            check(cuMemAddressReserve(&base_, slab_ * slabs, 0, 0, 0));
            reserved_ = slab_ * slabs;
        }
    }

    void grow() override {
        Current current(context_);
        if (slab_ > reserved_ - mapped_) throw std::logic_error("VMM address space exhausted");
        CUmemGenericAllocationHandle handle;
        check(cuMemCreate(&handle, slab_, &prop_, 0));
        const auto addr = base_ + mapped_;
        const auto status = cuMemMap(addr, slab_, 0, handle, 0);
        // Once mapped, the mapping itself keeps the allocation alive.
        const auto released = cuMemRelease(handle);
        check(status);
        CUmemAccessDesc access{};
        access.location = prop_.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        try {
            check(released);
            check(cuMemSetAccess(addr, slab_, &access, 1));
        } catch (...) {
            cuMemUnmap(addr, slab_);
            throw;
        }
        mapped_ += slab_;
    }

    void shrink() override {
        Current current(context_);
        check(cuMemUnmap(base_ + mapped_ - slab_, slab_));
        mapped_ -= slab_;
    }

    void zero(std::size_t offset, std::size_t bytes) override {
        Current current(context_);
        check(cudaMemset(reinterpret_cast<void*>(base_ + offset), 0, bytes));
        check(cudaStreamSynchronize(nullptr));
    }

    void write(std::size_t offset, const void* src, std::size_t bytes) override {
        Current current(context_);
        check(cudaMemcpy(reinterpret_cast<void*>(base_ + offset), src, bytes, cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));
    }

    void read(std::size_t offset, void* dst, std::size_t bytes) const override {
        Current current(context_);
        check(cudaMemcpy(dst, reinterpret_cast<void*>(base_ + offset), bytes, cudaMemcpyDeviceToHost));
    }

    void transfer(std::size_t dst, std::size_t src, std::size_t bytes, bool swap) override {
        Current current(context_);
        auto* d = reinterpret_cast<uint4*>(base_ + dst);
        auto* s = reinterpret_cast<uint4*>(base_ + src);
        const auto count = bytes / sizeof(uint4);
        constexpr unsigned threads = 128;
        const auto blocks = static_cast<unsigned>(
            std::min<std::size_t>(65535, (count + threads - 1) / threads));
        if (swap) move_fp8<true><<<blocks, threads>>>(d, s, count);
        else move_fp8<false><<<blocks, threads>>>(d, s, count);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr)); // Complete before publishing or unmapping.
    }
};

} // namespace

bool cuda_available() noexcept {
    int device = 0, major = 0, minor = 0, vmm = 0;
    return cuInit(0) == CUDA_SUCCESS && cudaGetDevice(&device) == cudaSuccess
        && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess
        && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess
        && (major > 8 || (major == 8 && minor >= 6))
        && cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                device) == CUDA_SUCCESS && vmm;
}

namespace detail {
std::unique_ptr<Storage> make_cuda_storage() { return std::make_unique<CudaStorage>(); }
} // namespace detail
} // namespace kv_vmm
