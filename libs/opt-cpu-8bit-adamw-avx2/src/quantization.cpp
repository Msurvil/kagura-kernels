#include "opt8bit/quantization.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace opt8bit {

Codebook::Codebook(Moment kind) noexcept
    : zero_(kind == Moment::momentum ? 128 : 0) {
    if (kind == Moment::momentum) {
        // Double the number of samples in each successive decimal decade.
        // The unmatched negative code extends the range near zero.
        values_[127] = -1.0e-8f;
        double lo = 1.0e-7;
        for (int count = 1; count <= 64; count *= 2, lo *= 10.0) {
            const int intervals = count == 64 ? count - 1 : count;
            for (int j = 0; j < count; ++j) {
                const auto level = static_cast<float>(lo * (1.0 + 9.0 * j / intervals));
                values_[128 + count + j] = level;
                values_[127 - count - j] = -level;
            }
        }
    } else {
        // Squared gradients can span twice the decades of the first moment.
        // A power curve places the first positive level near 3.6e-15.
        for (std::size_t i = 1; i < values_.size(); ++i) {
            const double x = static_cast<double>(i) / 255;
            const double cube = x * x * x;
            values_[i] = static_cast<float>(cube * cube);
        }
    }
    lower_[0] = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 1; i < values_.size(); ++i) {
        lower_[i] = (values_[i - 1] + values_[i]) * 0.5f;
    }
}

const Codebook& codebook(Moment kind) noexcept {
    static const Codebook momentum{Moment::momentum};
    static const Codebook variance{Moment::variance};
    return kind == Moment::momentum ? momentum : variance;
}

std::uint8_t Codebook::encode(float normalized) const noexcept {
    const auto end = std::upper_bound(lower_.begin() + 1, lower_.end(), normalized);
    return static_cast<std::uint8_t>(end - lower_.begin() - 1);
}

float MomentView::at(std::size_t index) const {
    if (index >= codes.size() || index / block_size >= scales.size()) {
        throw std::out_of_range("moment index outside stored state");
    }
    return codebook(kind).decode(codes[index], scales[index / block_size]);
}

} // namespace opt8bit
