#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace parity {
class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}
    constexpr std::uint64_t next() noexcept {
        auto z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
private:
    std::uint64_t state_;
};

enum class Pattern { normal, outliers, subnormal, alternating, cancellation, power_law };
std::string_view name(Pattern) noexcept;

// Fill a row-major matrix and its shared activation vector.
void generate(Pattern, std::uint64_t seed, std::span<float> weights, std::span<float> activations);
} // namespace parity
