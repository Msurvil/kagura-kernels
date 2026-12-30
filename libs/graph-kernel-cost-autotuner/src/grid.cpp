#include "gkca/grid.hpp"

#include <limits>
#include <stdexcept>

namespace gkca {

Grid::Grid(Axis tiles_m, Axis tiles_n, Axis unrolls)
    : axes_{tiles_m, tiles_n, unrolls} {
    for (auto axis = axes_.size(); axis > 0;) {
        --axis;
        const auto values = axes_[axis];
        if (values.empty() || values.size() > std::numeric_limits<std::uint32_t>::max() / size_) {
            throw std::invalid_argument("empty axis or schedule count exceeds uint32_t");
        }
        std::uint32_t previous = 0;
        for (const auto value : values) {
            if (value <= previous) {
                throw std::invalid_argument("axis must be positive and strictly increasing");
            }
            previous = value;
        }
        lengths_[axis] = static_cast<std::uint32_t>(values.size());
        strides_[axis] = size_;
        size_ *= lengths_[axis];
    }
}

Schedule Grid::decode(std::uint32_t index) const noexcept {
    return {axes_[0][index / strides_[0]],
            axes_[1][index / strides_[1] % lengths_[1]],
            axes_[2][index % lengths_[2]]};
}

Schedule Grid::at(std::uint32_t index) const {
    if (index >= size_) {
        throw std::out_of_range("schedule index outside grid");
    }
    return decode(index);
}

} // namespace gkca
