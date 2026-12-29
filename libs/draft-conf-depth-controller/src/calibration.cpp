#include "conf_depth/calibration.hpp"

#include <cmath>
#include <stdexcept>

namespace conf_depth {

Calibrator::Calibrator(double decay) : decay_(decay) {
    if (!(decay >= 0.0 && decay <= 1.0)) {
        throw std::invalid_argument("decay must be in [0, 1]");
    }
    for (std::size_t i = 0; i < knot_count; ++i) {
        fitted_[i] = static_cast<double>(i) / (knot_count - 1);
    }
}

double Calibrator::predict(double confidence) const noexcept {
    if (!(confidence >= 0.0 && confidence <= 1.0)) {
        return 0.0;
    }
    const double position = confidence * (knot_count - 1);
    const auto left = static_cast<std::size_t>(position);
    if (left == knot_count - 1) {
        return fitted_.back();
    }
    return std::lerp(fitted_[left], fitted_[left + 1], position - static_cast<double>(left));
}

bool Calibrator::observe(double confidence, bool accepted) noexcept {
    if (!(confidence >= 0.0 && confidence <= 1.0)) {
        return false;
    }
    const auto bin = static_cast<std::size_t>(confidence * (knot_count - 1) + 0.5);
    for (std::size_t i = 0; i < knot_count; ++i) {
        trials_[i] *= decay_;
        successes_[i] *= decay_;
    }
    trials_[bin] += 1.0;
    successes_[bin] += accepted ? 1.0 : 0.0;
    fit();
    return true;
}

void Calibrator::fit() noexcept {
    // Weighted isotonic regression. Each knot has one permanent observation
    // at its original probability so unused regions drift back to identity.
    struct Block {
        double successes;
        double weight;
        std::size_t end;

        double mean() const noexcept { return successes / weight; }
    };
    std::array<Block, knot_count> blocks;
    std::size_t count = 0;
    for (std::size_t i = 0; i < knot_count; ++i) {
        const double prior = static_cast<double>(i) / (knot_count - 1);
        blocks[count++] = {successes_[i] + prior, trials_[i] + 1.0, i + 1};
        while (count >= 2 && blocks[count - 2].mean() > blocks[count - 1].mean()) {
            const Block right = blocks[--count];
            Block& left = blocks[count - 1];
            left.successes += right.successes;
            left.weight += right.weight;
            left.end = right.end;
        }
    }
    std::size_t knot = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double value = blocks[i].mean();
        while (knot < blocks[i].end) {
            fitted_[knot++] = value;
        }
    }
}

}  // namespace conf_depth
