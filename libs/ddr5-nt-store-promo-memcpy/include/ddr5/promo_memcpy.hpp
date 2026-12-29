#pragma once

#include <cstddef>

namespace ddr5 {

inline constexpr std::size_t preferred_alignment = 64;

// True when this build can use its AVX2 kernels on the current CPU and OS.
[[nodiscard]] bool avx2_available() noexcept;

// All three functions return dst. Nonempty ranges must be valid and disjoint
// (identical pointers are a no-op). Zero bytes permits null pointers.
//
// Stream complete 64-byte destination lines and fence the streaming stores
// before returning. Partial lines and machines without AVX2 use std::memcpy.
void* copy_nt(void* dst, const void* src, std::size_t bytes) noexcept;

// Use regular unaligned AVX2 stores, falling back to std::memcpy.
void* copy_regular(void* dst, const void* src, std::size_t bytes) noexcept;

// Delegate to the platform's std::memcpy, which may itself stream stores.
void* copy_memcpy(void* dst, const void* src, std::size_t bytes) noexcept;

} // namespace ddr5
