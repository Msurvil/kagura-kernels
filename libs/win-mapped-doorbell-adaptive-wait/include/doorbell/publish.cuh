// SPDX-License-Identifier: MIT
#pragma once

#include "doorbell/doorbell.hpp"

namespace doorbell::gpu {

// Invoke from a single publishing thread after the payload is ready.
// The device alias points to global memory. No device C++ atomic operations
// or host-native read-modify-write support are required.
__device__ inline void publish(DoorbellSlot* slot, std::uint64_t sequence,
                               std::uint64_t value) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                 : : "l"(&slot->payload), "l"(value) : "memory");
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 : : "l"(&slot->seq), "l"(sequence) : "memory");
}

} // namespace doorbell::gpu
