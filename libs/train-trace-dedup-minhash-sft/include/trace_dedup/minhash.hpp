#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace trace_dedup {

using Shingle = std::uint64_t;
enum class Unit { token, byte };

struct Shingling {
    std::size_t k = 5;
    Unit unit = Unit::token;
};

// Writes sorted, distinct keys to storage. normalized.size() slots always suffice.
// A nonempty input shorter than k produces a single key.
[[nodiscard]] std::span<const Shingle> shingles_into(std::string_view normalized,
                                                     std::span<Shingle> storage,
                                                     Shingling options = {});

// Both sets must be sorted with no repeated keys.
[[nodiscard]] double jaccard(std::span<const Shingle> left, std::span<const Shingle> right) noexcept;

inline constexpr std::size_t num_hashes = 128;
using Signature = std::array<std::uint32_t, num_hashes>;

class MinHasher {
public:
    static constexpr std::uint64_t prime = 4294967291ULL;
    static constexpr std::uint64_t default_seed = 0xe1b593c7d84a60f2ULL;

    explicit MinHasher(std::uint64_t seed = default_seed) noexcept;
    [[nodiscard]] Signature signature(std::span<const Shingle> set) const noexcept;
    [[nodiscard]] static double estimate(const Signature& left, const Signature& right) noexcept;

private:
    std::array<std::uint32_t, num_hashes> a_{};
    std::array<std::uint32_t, num_hashes> b_{};
};

} // namespace trace_dedup
