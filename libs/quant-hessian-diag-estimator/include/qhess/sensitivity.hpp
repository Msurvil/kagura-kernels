#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace qhess {

inline constexpr std::array bitwidths{1.5, 2.0, 4.0, 8.0};
using ErrorCurve = std::array<double, bitwidths.size()>;

struct Sensitivity {
    std::uint64_t weight_count{};
    ErrorCurve error{};

    [[nodiscard]] double sensitivity_score() const noexcept { return error.front(); }
    // Entry zero is the baseline. Later entries price the preceding upgrade.
    [[nodiscard]] ErrorCurve delta_error_per_byte() const;
};

// group_size == 0 uses a single scale. The last group may be shorter.
// Supply one ErrorCurve per weight to also retain individual contributions.
[[nodiscard]] Sensitivity estimate_sensitivity(std::span<const double> weights,
                                               std::span<const double> diagonal,
                                               std::span<ErrorCurve> per_weight = {},
                                               std::size_t group_size = 0);

} // namespace qhess
