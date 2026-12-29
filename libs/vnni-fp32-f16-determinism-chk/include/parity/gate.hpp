#pragma once

#include "parity/kernels.hpp"
#include "parity/metrics.hpp"

namespace parity {
struct Thresholds {
    double cosine_floor = 0.99;
    double max_abs_ceiling = std::numeric_limits<double>::infinity();
    double overlap_floor = 0.8;
    bool strict_finite = true;
    bool require_bit_exact = true;
};

enum class Check { finite_pairs, nonfinite_values, cosine, max_abs, overlap, repeatability };
std::string_view name(Check) noexcept;

struct Violation {
    Check check{};
    double observed{};
    double limit{};
};
struct GateReport {
    Kernel kernel{};
    Thresholds policy{};
    ParityMetrics metrics{};
    Repeatability repeatability{};
    std::array<Violation, 6> violations{};
    std::size_t count{};

    bool passed() const noexcept { return count == 0; }
    std::span<const Violation> failures() const noexcept {
        return std::span{violations}.first(count);
    }
};

class DeterminismGate {
public:
    void set(Kernel, Thresholds);
    Thresholds get(Kernel) const;
    GateReport assess(Kernel, const ParityMetrics&, const Repeatability&) const;
private:
    std::array<Thresholds, 4> policies_{};
};
} // namespace parity
