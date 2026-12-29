#pragma once

#include <span>

namespace ocs {

struct Quality {
    double sqnr_db;
    double cosine;
};

Quality measure(std::span<const float> reference, std::span<const float> approximation);

} // namespace ocs
