#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace xmm_lut {

inline constexpr std::size_t block_size = 256;
inline constexpr std::size_t keys_per_block = block_size / 8;

using Lanes = std::array<std::int8_t, 8>;

// The high-half load takes a double pointer. The payload is only ever moved
// or bit-cast. It never participates in floating-point arithmetic.
struct alignas(8) Entry {
    double payload;

    constexpr Lanes lanes() const noexcept { return std::bit_cast<Lanes>(payload); }
};
static_assert(sizeof(Entry) == 8);

template<std::size_t N>
struct alignas(64) Codebook {
    static_assert(N == 256 || N == 2048);
    Entry entries[N];
};

extern const Codebook<256> lut256;
extern const Codebook<2048> lut2048;

template<std::size_t N>
const Codebook<N>& codebook() noexcept {
    static_assert(N == 256 || N == 2048);
    if constexpr (N == 256) return lut256;
    else return lut2048;
}

struct alignas(32) Q8 {
    std::array<std::uint8_t, block_size> values;
};
static_assert(sizeof(Q8) == block_size);

using Keys = std::array<std::uint16_t, keys_per_block>;

template<std::size_t N>
struct PackedBlock {
    static_assert(N == 256 || N == 2048);
    static constexpr unsigned bits = N == 256 ? 8 : 11;
    std::array<std::uint8_t, keys_per_block * bits / 8> bytes;

    // Consecutive keys, least significant bit first. Requires pos < 32.
    constexpr std::uint16_t key(std::size_t pos) const noexcept {
        if constexpr (N == 256) return bytes[pos];
        const auto i = pos * bits / 8;
        const auto shift = (pos * bits) % 8;
        unsigned word = bytes[i] | (unsigned{bytes[i + 1]} << 8);
        if (shift > 5) word |= unsigned{bytes[i + 2]} << 16;
        return static_cast<std::uint16_t>((word >> shift) & 2047u);
    }
};
static_assert(sizeof(PackedBlock<256>) == 32);
static_assert(sizeof(PackedBlock<2048>) == 44);

// An invalid key leaves the destination unchanged.
template<std::size_t N>
constexpr bool pack(const Keys& keys, PackedBlock<N>& dst) noexcept {
    PackedBlock<N> next{};
    unsigned pending = 0, used = 0;
    std::size_t out = 0;
    for (const auto key : keys) {
        if (key >= N) return false;
        pending |= unsigned{key} << used;
        used += next.bits;
        while (used >= 8) {
            next.bytes[out++] = static_cast<std::uint8_t>(pending);
            pending >>= 8;
            used -= 8;
        }
    }
    dst = next;
    return true;
}

} // namespace xmm_lut
