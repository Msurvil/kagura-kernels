#include "detail.hpp"

#include <cmath>

namespace dpo::detail {

void summarize(std::span<const Pair> pairs, Diagnostics& diagnostics) noexcept {
    if (pairs.empty()) {
        return;
    }
    const double origin_x = pairs.front().chosen->length;
    const double origin_y = pairs.front().rejected->length;
    double mean_x = 0.0, mean_y = 0.0;
    double xx = 0.0, xy = 0.0, yy = 0.0;
    double count = 0.0;
    for (const Pair& pair : pairs) {
        ++diagnostics.margin_histogram[margin_bin(pair.margin())];
        if (pair.split == Split::Train) {
            ++diagnostics.train_pairs;
        } else {
            ++diagnostics.validation_pairs;
        }
        const double bias = length_bias(pair.chosen->length, pair.rejected->length);
        count += 1.0;
        diagnostics.mean_length_bias += (bias - diagnostics.mean_length_bias) / count;

        // Online centered sums preserve variation when lengths have a large offset.
        const double x = pair.chosen->length - origin_x;
        const double y = pair.rejected->length - origin_y;
        const double dx = x - mean_x;
        const double dy = y - mean_y;
        mean_x += dx / count;
        mean_y += dy / count;
        xx += dx * (x - mean_x);
        xy += dx * (y - mean_y);
        yy += dy * (y - mean_y);
    }
    if (xx > 0.0 && yy > 0.0) {
        diagnostics.length_correlation = std::clamp(xy / std::sqrt(xx * yy), -1.0, 1.0);
    }
}

} // namespace dpo::detail
