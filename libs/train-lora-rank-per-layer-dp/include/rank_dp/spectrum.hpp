#pragma once

#include "rank_dp/allocator.hpp"

namespace rank_dp {

// Singular values must be finite, nonnegative and sorted in descending order.
[[nodiscard]] Errors tail_errors(std::span<const double> singular_values,
                                 double scale = 1.0);

struct RandomizedSvd {
    std::uint64_t seed = 12345;
    std::size_t oversampling = 8;
    std::size_t power_iterations = 1;
};

// Matrix overloads take a dense row-major residual. The scale multiplies
// squared Frobenius error, e.g. for calibration against measured KL.
[[nodiscard]] Errors exact_svd_errors(std::span<const double> residual,
                                      std::size_t rows, std::size_t columns,
                                      double scale = 1.0);
[[nodiscard]] Errors randomized_svd_errors(std::span<const double> residual,
                                           std::size_t rows, std::size_t columns,
                                           RandomizedSvd options = {}, double scale = 1.0);

} // namespace rank_dp
