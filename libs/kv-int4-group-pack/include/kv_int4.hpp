// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace kv_int4 {

inline constexpr std::size_t group_size = 32;

// Metadata consists of native-endian IEEE binary16 bit patterns.
// Byte i holds sample 2*i in its low nibble and 2*i+1 in its high nibble.
struct BlockKVQ4Asym {
    std::uint16_t scale;
    std::uint16_t zero_min;
    std::uint8_t qs[16];
};

struct BlockKVQ4Sym {
    std::uint16_t scale;
    std::uint8_t qs[16];  // Stored nibble = signed quantized value + 8.
};

static_assert(std::is_trivially_copyable_v<BlockKVQ4Asym> && sizeof(BlockKVQ4Asym) == 20);
static_assert(std::is_trivially_copyable_v<BlockKVQ4Sym> && sizeof(BlockKVQ4Sym) == 18);

enum class Backend { Auto, Scalar, AVX2 };

// Auto prefers AVX2 with FMA. Unavailable requests fall back to Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// dim counts float elements, with one block per group_size elements.
// Provide non-overlapping buffers. Zero or incomplete dimensions are no-ops
// (dot returns 0). No additional SIMD alignment is required.
void pack_fp32_to_kv_q4_asym(const float* src, BlockKVQ4Asym* dst, std::size_t dim,
                             Backend backend = Backend::Auto) noexcept;
void pack_fp32_to_kv_q4_sym(const float* src, BlockKVQ4Sym* dst, std::size_t dim,
                            Backend backend = Backend::Auto) noexcept;

void unpack_kv_q4_asym_to_fp32(const BlockKVQ4Asym* src, float* dst, std::size_t dim,
                               Backend backend = Backend::Auto) noexcept;
void unpack_kv_q4_sym_to_fp32(const BlockKVQ4Sym* src, float* dst, std::size_t dim,
                              Backend backend = Backend::Auto) noexcept;

[[nodiscard]] float dot_fp32_kv_q4_asym(const float* query, const BlockKVQ4Asym* keys,
                                        std::size_t dim, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] float dot_fp32_kv_q4_sym(const float* query, const BlockKVQ4Sym* keys,
                                       std::size_t dim, Backend backend = Backend::Auto) noexcept;

// out[i] += weight * decoded(values[i])
void weighted_accum_kv_q4(float* out, float weight, const BlockKVQ4Asym* values,
                          std::size_t dim, Backend backend = Backend::Auto) noexcept;
void weighted_accum_kv_q4(float* out, float weight, const BlockKVQ4Sym* values,
                          std::size_t dim, Backend backend = Backend::Auto) noexcept;

}  // namespace kv_int4
