#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>

namespace workload {

inline constexpr int experts = 128;
inline constexpr int topic_length = 4096;
using Batch = std::array<int, 4>;

// Quantized Zipf weights and a fixed integer generator avoid dependence on
// library-specific distribution algorithms. Each routing step is top-four.
class Trace {
public:
    explicit Trace(bool shifting) : shifting_(shifting) {
        std::uint32_t sum = 0;
        for (int i = 0; i < experts; ++i) {
            sum += 1'000'000u / (i + 1);
            cumulative_[i] = sum;
        }
    }

    Batch next() {
        if (shifting_ && step_ && step_ % topic_length == 0) offset_ = (offset_ + 37) % experts;
        ++step_;
        Batch ids{};
        for (auto it = ids.begin(); it != ids.end(); ++it) {
            int expert;
            do {
                const auto draw = (std::uint64_t{random_()} * cumulative_.back()) >> 32;
                const auto rank = std::upper_bound(cumulative_.begin(), cumulative_.end(), draw)
                                - cumulative_.begin();
                expert = (offset_ + static_cast<int>(rank)) % experts;
            } while (std::find(ids.begin(), it, expert) != it);
            *it = expert;
        }
        return ids;
    }

private:
    bool shifting_;
    std::uint64_t step_ = 0;
    int offset_ = 0;
    std::mt19937 random_{8128};
    std::array<std::uint32_t, experts> cumulative_{};
};

}  // namespace workload
