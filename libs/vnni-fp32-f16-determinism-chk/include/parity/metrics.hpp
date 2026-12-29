#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace parity {
// Signed zeros occupy the same position. NaNs have no ordered distance.
constexpr std::uint32_t ulp_distance(float a, float b) noexcept {
    constexpr std::uint32_t sign = 0x80000000u;
    auto ordered = [](std::uint32_t u) {
        return (u & sign) ? sign - (u & ~sign) : sign + u;
    };
    const auto x = std::bit_cast<std::uint32_t>(a);
    const auto y = std::bit_cast<std::uint32_t>(b);
    if ((x & ~sign) > 0x7f800000u || (y & ~sign) > 0x7f800000u)
        return std::numeric_limits<std::uint32_t>::max();
    const auto u = ordered(x), v = ordered(y);
    return u > v ? u - v : v - u;
}

struct ParityMetrics {
    std::size_t samples{}, finite_pairs{}, nan_count{}, inf_count{};
    double cosine{}, l2_relative_error{}, max_abs_err{}, p99_relative_error{};
    std::uint32_t max_ulp{};
    std::size_t top_k{}, common_top_k{};
    double top_k_overlap{}, kendall_tau{};
};

// Reuse a reserved workspace for allocation-free evaluations.
class MetricsWorkspace {
public:
    void reserve(std::size_t n);
    ParityMetrics evaluate(std::span<const double>, std::span<const float>, std::size_t k);
    ParityMetrics evaluate(std::span<const float>, std::span<const float>, std::size_t k);
private:
    template<class T>
    ParityMetrics compute(std::span<const T>, std::span<const float>, std::size_t);
    std::vector<double> errors_;
    std::vector<std::size_t> ref_order_, test_order_, ranks_, tree_;
};

ParityMetrics evaluate(std::span<const double> reference, std::span<const float> actual,
                       std::size_t k = 5);
ParityMetrics evaluate(std::span<const float> reference, std::span<const float> actual,
                       std::size_t k = 5);

struct Repeatability {
    std::size_t runs{};
    bool bit_exact{};
    std::size_t first_thread_count{}, first_iteration{}, first_index{};
    std::uint32_t expected_bits{}, observed_bits{};
};

// The first invocation supplies the baseline. Each later run is compared
// byte-for-byte, including signed zeros and NaN payloads.
template<class Runner>
Repeatability check_repeatability(std::span<float> baseline, std::span<float> scratch,
                                  std::span<const std::size_t> thread_counts,
                                  std::size_t repeats, Runner&& run) {
    const std::less<const float*> before;
    if (baseline.size() != scratch.size() || thread_counts.empty() || repeats < 2)
        throw std::invalid_argument("need equal buffers, thread counts and at least two repeats");
    if (!baseline.empty() && before(baseline.data(), scratch.data() + scratch.size()) &&
        before(scratch.data(), baseline.data() + baseline.size()))
        throw std::invalid_argument("overlapping repeatability buffers");
    for (auto count : thread_counts)
        if (!count) throw std::invalid_argument("zero threads");
    Repeatability result;
    result.bit_exact = true;
    for (auto count : thread_counts) {
        for (std::size_t r = 0; r < repeats; ++r) {
            run(result.runs == 0 ? baseline : scratch, count);
            if (result.runs++ == 0 || !result.bit_exact) continue;
            for (std::size_t i = 0; i < baseline.size(); ++i) {
                const auto a = std::bit_cast<std::uint32_t>(baseline[i]);
                const auto b = std::bit_cast<std::uint32_t>(scratch[i]);
                if (a == b) continue;
                result.bit_exact = false;
                result.first_thread_count = count;
                result.first_iteration = r;
                result.first_index = i;
                result.expected_bits = a;
                result.observed_bits = b;
                break;
            }
        }
    }
    return result;
}
} // namespace parity
