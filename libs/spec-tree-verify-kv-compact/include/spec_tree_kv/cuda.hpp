#pragma once

#include "spec_tree_kv/plan.hpp"

#include <cuda_runtime_api.h>

namespace spec_tree_kv {

// The schedule is passed by value at launch. Only the KV pool lives on device.
cudaError_t compact_kv_slots_async(void* device_pool, std::size_t pool_bytes,
                                   std::size_t slot_bytes, const CompactionPlan& plan,
                                   cudaStream_t stream = nullptr) noexcept;

// Maximum per-thread local storage across the aligned and byte kernels.
cudaError_t compact_kv_local_bytes(std::size_t& bytes) noexcept;

} // namespace spec_tree_kv
