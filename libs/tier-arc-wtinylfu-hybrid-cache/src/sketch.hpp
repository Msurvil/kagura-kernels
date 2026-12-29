// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace tier_cache::detail {

// Blocked Count-Min Sketch. The four rows use independent nibbles of the
// hash. Each block has a three-probe Bloom doorkeeper and one epoch tag.
class Sketch {
    struct alignas(64) Block {
        std::array<std::uint64_t, 4> rows{};
        std::array<std::uint64_t, 3> door{};
        std::uint64_t epoch = 0;

        void age(std::uint64_t now) noexcept {
            const auto elapsed = now - epoch;
            if (!elapsed) return;
            if (elapsed >= 4) {
                rows = {};
            } else {
                const auto mask = (0xfULL >> elapsed) * 0x1111111111111111ULL;
                for (auto& word : rows) word = (word >> elapsed) & mask;
            }
            door = {};
            epoch = now;
        }

        template<bool record>
        unsigned frequency(std::uint64_t hash) noexcept {
            bool seen = true;
            for (unsigned i = 0; i < door.size(); ++i) {
                const auto bit = 1ULL << ((hash >> (30 + i * 6)) & 63);
                seen &= (door[i] & bit) != 0;
                if constexpr (record) door[i] |= bit;
            }
            if constexpr (record) {
                if (!seen) return 1;
            }
            unsigned least = 15;
            for (unsigned i = 0; i < rows.size(); ++i) {
                const unsigned shift = static_cast<unsigned>((hash >> (48 + i * 4)) & 15) * 4;
                auto count = static_cast<unsigned>((rows[i] >> shift) & 15);
                if constexpr (record) {
                    if (count != 15) {
                        rows[i] += 1ULL << shift;
                        ++count;
                    }
                }
                least = std::min(least, count);
            }
            return least + static_cast<unsigned>(seen);
        }
    };

    std::vector<Block> blocks_;
    std::uint64_t period_;
    std::uint64_t remaining_;
    std::uint64_t epoch_ = 0;

    Block& block(std::uint64_t hash) noexcept {
        auto& b = blocks_[hash & (blocks_.size() - 1)];
        b.age(epoch_);
        return b;
    }

public:
    explicit Sketch(std::uint32_t slots)
        : blocks_(std::bit_ceil(std::max(64u, slots))),
          period_(10 * blocks_.size()), remaining_(period_) {}

    unsigned record(std::uint64_t hash) noexcept {
        if (!remaining_) {
            remaining_ = period_;
            ++epoch_;
        }
        --remaining_;
        return block(hash).frequency<true>(hash);
    }

    unsigned estimate(std::uint64_t hash) noexcept {
        return block(hash).frequency<false>(hash);
    }
};

} // namespace tier_cache::detail
