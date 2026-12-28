// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace sampler_warp {

static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24);
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);

class Philox {
public:
    using Counter = std::array<std::uint32_t, 4>;
    using Key = std::array<std::uint32_t, 2>;

    // Philox-4x32-10. Word order is defined arithmetically, independent of byte order.
    [[nodiscard]] static constexpr Counter block(Counter c, Key k) noexcept {
        for (int round = 0; round < 10; ++round) {
            const auto a = std::uint64_t{0xD2511F53} * c[0];
            const auto b = std::uint64_t{0xCD9E8D57} * c[2];
            c = {high(b) ^ c[1] ^ k[0], low(b), high(a) ^ c[3] ^ k[1], low(a)};
            k[0] += 0x9E3779B9u;
            k[1] += 0xBB67AE85u;
        }
        return c;
    }

    explicit constexpr Philox(std::uint64_t seed = 0, std::uint64_t stream = 0,
                              std::uint64_t block_index = 0) noexcept
        : key_{low(seed), high(seed)}, stream_(stream), index_(block_index) {}

    [[nodiscard]] constexpr std::uint32_t next_u32() noexcept {
        if (lane_ == 4) {
            buffer_ = block({low(index_), high(index_), low(stream_), high(stream_)}, key_);
            ++index_;
            lane_ = 0;
        }
        return buffer_[lane_++];
    }

    [[nodiscard]] constexpr float uniform_float() noexcept {
        return static_cast<float>(next_u32() >> 8) * 0x1p-24f;
    }

    [[nodiscard]] constexpr double uniform_double() noexcept {
        // Sequence the two reads explicitly, including at block boundaries.
        const auto hi = std::uint64_t{next_u32()} << 21;
        const auto lo = next_u32() >> 11;
        return static_cast<double>(hi | lo) * 0x1p-53;
    }

private:
    static constexpr std::uint32_t low(std::uint64_t x) noexcept {
        return static_cast<std::uint32_t>(x);
    }
    static constexpr std::uint32_t high(std::uint64_t x) noexcept {
        return static_cast<std::uint32_t>(x >> 32);
    }

    Key key_;
    std::uint64_t stream_;
    std::uint64_t index_;
    Counter buffer_{};
    unsigned lane_ = 4;
};

} // namespace sampler_warp
