#pragma once

#include <array>
#include <cstddef>

namespace conf_depth {

class Calibrator {
public:
    // Each observation scales the weight of all previous observations by decay.
    explicit Calibrator(double decay = 0.995);

    // Linear interpolation on a monotone grid. Invalid confidences return zero.
    [[nodiscard]] double predict(double confidence) const noexcept;

    // Use the raw top probability from a step reached during verification.
    // Invalid observations return false and leave the model untouched.
    bool observe(double confidence, bool accepted) noexcept;

private:
    static constexpr std::size_t knot_count = 21;
    using Grid = std::array<double, knot_count>;

    void fit() noexcept;

    double decay_;
    Grid trials_{};
    Grid successes_{};
    Grid fitted_{};
};

}  // namespace conf_depth
