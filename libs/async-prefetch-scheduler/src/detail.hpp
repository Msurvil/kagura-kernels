// SPDX-License-Identifier: MIT
#pragma once

#include "aps/types.hpp"

#include <limits>
#include <stdexcept>

namespace aps::detail {

inline Shape checked(Shape shape) {
    shape.validate();
    return shape;
}

template<class T>
T product(T a, T b) {
    if (b && a > std::numeric_limits<T>::max() / b) {
        throw std::overflow_error("product exceeds representable range");
    }
    return a * b;
}

template<class T>
T sum(T a, T b) {
    if (a > std::numeric_limits<T>::max() - b) {
        throw std::overflow_error("sum exceeds representable range");
    }
    return a + b;
}

} // namespace aps::detail
