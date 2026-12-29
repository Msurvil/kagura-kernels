#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace draft_overlap {

inline constexpr std::size_t max_active = 64;

// Bin m is the probability of exactly m CPU misses among active() experts.
class MissDistribution {
public:
    static MissDistribution binomial(std::size_t active, double hit_rate);
    static MissDistribution empirical(std::span<const std::uint64_t> counts);
    static MissDistribution simulate(std::size_t active, double hit_rate,
                                     std::uint64_t layers, std::uint64_t seed);

    [[nodiscard]] std::size_t active() const noexcept { return active_; }
    [[nodiscard]] std::span<const double> probabilities() const noexcept {
        return {mass_.data(), active_ + 1};
    }
    // Tracks mathematical support even when an extreme bin rounds to zero.
    [[nodiscard]] std::size_t most_misses() const noexcept { return most_misses_; }

private:
    explicit MissDistribution(std::size_t active) : active_(active) {}
    void normalize();

    std::size_t active_;
    std::size_t most_misses_ = 0;
    std::array<double, max_active + 1> mass_{};
};

} // namespace draft_overlap
