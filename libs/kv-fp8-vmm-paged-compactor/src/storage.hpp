// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <memory>

namespace kv_vmm::detail {

// All offsets are relative to a slab-aligned arena. No operation spans slabs.
class Storage {
public:
    virtual ~Storage() = default;
    virtual std::size_t granularity() const = 0;
    virtual void reserve(std::size_t slab_bytes, std::size_t slabs) = 0;
    virtual void grow() = 0;
    virtual void shrink() = 0;
    virtual void zero(std::size_t offset, std::size_t bytes) = 0;
    virtual void write(std::size_t offset, const void* src, std::size_t bytes) = 0;
    virtual void read(std::size_t offset, void* dst, std::size_t bytes) const = 0;
    virtual void transfer(std::size_t dst, std::size_t src, std::size_t bytes, bool swap) = 0;
};

#ifdef KV_VMM_HAS_CUDA
std::unique_ptr<Storage> make_cuda_storage();
#endif

} // namespace kv_vmm::detail
