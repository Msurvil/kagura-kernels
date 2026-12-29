#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace mla {

inline constexpr std::uint32_t max_rows = 8;
inline constexpr int latent_size = 512;
inline constexpr int rope_size = 64;
inline constexpr int blocks = 4;
inline constexpr int latent_block = latent_size / blocks;
inline constexpr int rope_block = rope_size / blocks;

// A batch consists of 1..8 consecutive rows, oldest first.
struct alignas(16) Row {
    float c_kv[latent_size];
    float k_pe[rope_size];
};

// Each byte of k_pe holds an even channel in bits 0..3 and an odd one in 4..7.
struct alignas(16) Slot {
    std::uint8_t c_kv[latent_size];
    std::uint8_t k_pe[rope_size / 2];
    float c_scale[blocks];
    float k_scale[blocks];
};

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(std::is_trivially_copyable_v<Row> && sizeof(Row) == 2304);
static_assert(std::is_trivially_copyable_v<Slot> && sizeof(Slot) == 576);
static_assert(offsetof(Slot, k_pe) == 512 && offsetof(Slot, c_scale) == 544 &&
              offsetof(Slot, k_scale) == 560);

void pack_row(const Row& input, Slot& output) noexcept;
void unpack(const Slot& input, Row& output) noexcept;

// The caller owns all storage. Buffers and next must not overlap.
// next is the next slot to write, interpreted modulo the ring capacity.
// Returns false on invalid sizes, leaving both ring and next untouched.
[[nodiscard]] bool pack(std::span<const Row> rows, std::span<Slot> ring,
                        std::uint32_t& next) noexcept;

} // namespace mla
