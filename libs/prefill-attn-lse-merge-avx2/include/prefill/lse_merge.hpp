#pragma once

#include "prefill/bf16.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <span>

namespace prefill {

inline constexpr std::size_t max_head_dim = 512;
inline constexpr double masked = -std::numeric_limits<double>::infinity();

[[nodiscard]] constexpr bool valid_head_dim(std::size_t dim) noexcept {
    return dim == 64 || dim == 128 || dim == 192 || dim == 256 || dim == max_head_dim;
}

enum class Backend { automatic, scalar, avx2_fma };
enum class Reduction { sequential, pairwise };
enum class Status {
    ok, invalid_dimension, invalid_shape, invalid_metadata, invalid_reduction, unavailable_backend
};

[[nodiscard]] bool avx2_fma_available() noexcept;

struct Stats {
    double max = masked;
    double sum_exp = 0;

    [[nodiscard]] constexpr bool empty() const noexcept { return sum_exp == 0 || max == masked; }
    [[nodiscard]] double lse() const noexcept;
};

struct Split {
    std::span<const float> output; // Normalized attention output, borrowed until consumed.
    Stats stats;

    [[nodiscard]] static constexpr Split from_lse(std::span<const float> output,
                                                  double lse) noexcept {
        return {output, {lse, lse == masked ? 0.0 : 1.0}};
    }
};

struct Result {
    Status status;
    Stats stats;
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return status == Status::ok; }
};

namespace detail {
struct Kernels;
}

// One head. Only the active prefix of values_ is initialized on the first add.
class Accumulator {
public:
    explicit Accumulator(std::size_t head_dim, Backend backend = Backend::automatic) noexcept;
    Accumulator(const Accumulator&) = delete;
    Accumulator& operator=(const Accumulator&) = delete;

    [[nodiscard]] Status status() const noexcept;
    [[nodiscard]] Stats stats() const noexcept { return stats_; }
    void reset() noexcept { stats_ = {}; }
    [[nodiscard]] Status add(Split split) noexcept;
    [[nodiscard]] Status combine(const Accumulator& other) noexcept;

    [[nodiscard]] Result finish(std::span<float> output) const noexcept;
    [[nodiscard]] Result finish(std::span<BFloat16> output) const noexcept;

private:
    std::size_t dim_;
    const detail::Kernels* kernels_;
    Stats stats_;
    alignas(32) std::array<double, max_head_dim> values_;
};

// Each call reduces one head. An empty reduction writes zeros and returns empty Stats.
[[nodiscard]] Result merge(std::span<const Split> splits, std::span<float> output,
                           Reduction order = Reduction::sequential,
                           Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Result merge(std::span<const Split> splits, std::span<BFloat16> output,
                           Reduction order = Reduction::sequential,
                           Backend backend = Backend::automatic) noexcept;

// Values are row-major [scores.size(), output.size()]. A -infinity score masks its row.
[[nodiscard]] Result attention_chunk(std::span<const float> scores, std::span<const float> values,
                                     std::span<float> output,
                                     Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Result attention_reference(std::span<const float> scores,
                                         std::span<const float> values,
                                         std::span<double> output) noexcept;

} // namespace prefill
