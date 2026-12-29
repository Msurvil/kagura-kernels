#include "grpo/advantage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace grpo {
namespace {

// Each lower score contributes +1/2, each higher score -1/2. This gives
// the midrank minus the mean rank, including for blocks of equal scores.
void centered_ranks(std::span<const double> rewards, std::span<double> values) {
    for (std::size_t i = 0; i < rewards.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const double step = rewards[i] > rewards[j] ? 0.5 : rewards[i] < rewards[j] ? -0.5 : 0.0;
            values[i] += step;
            values[j] -= step;
        }
    }
}

} // namespace

void normalize_advantages(std::span<const double> rewards, std::span<double> output,
                          AdvantageOptions options) {
    const auto n = rewards.size();
    if (n < min_group_size || n > max_group_size || output.size() != n) {
        throw std::invalid_argument("expected matching spans of 4 to 32 elements");
    }
    const auto mode = options.mode;
    if ((mode != AdvantageMode::standard && mode != AdvantageMode::rank &&
         mode != AdvantageMode::clipped) ||
        !std::isfinite(options.epsilon) || options.epsilon < 0 ||
        (mode == AdvantageMode::clipped &&
         (!std::isfinite(options.clip_limit) || options.clip_limit <= 0))) {
        throw std::invalid_argument("invalid advantage options");
    }

    double low = rewards.front();
    double high = low;
    for (const double r : rewards) {
        if (!std::isfinite(r)) {
            throw std::invalid_argument("rewards must be finite");
        }
        low = std::min(low, r);
        high = std::max(high, r);
    }
    if (low == high) {
        std::fill(output.begin(), output.end(), 0.0);
        return;
    }

    std::array<double, max_group_size> storage{};
    const std::span<double> values(storage.data(), n);
    const auto count = static_cast<double>(n);
    double scale = 1.0;
    double mean = 0.0;
    if (mode == AdvantageMode::rank) {
        centered_ranks(rewards, values);
    } else {
        // Shift clusters away from their common offset before averaging.
        // Choosing the point closest to zero also prevents overflow for
        // opposite signs. Scaling keeps the variance safe even at subnormals.
        const double origin = std::clamp(0.0, low, high);
        scale = std::max(high - origin, origin - low);
        for (std::size_t i = 0; i < n; ++i) {
            values[i] = (rewards[i] - origin) / scale;
            mean += values[i];
        }
        mean /= count;
    }

    double squares = 0.0;
    for (double& v : values) {
        v -= mean;
        squares += v * v;
    }
    const double deviation = std::sqrt(squares / count);
    // Compute scale / (scale * deviation + epsilon) without forming an
    // unbounded ratio or recovering a potentially subnormal deviation.
    double factor;
    if (options.epsilon > scale) {
        const double ratio = scale / options.epsilon;
        factor = ratio / (1.0 + deviation * ratio);
    } else {
        factor = 1.0 / (deviation + options.epsilon / scale);
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double a = values[i] * factor;
        output[i] = mode == AdvantageMode::clipped
                        ? std::clamp(a, -options.clip_limit, options.clip_limit)
                        : a;
    }
}

} // namespace grpo
