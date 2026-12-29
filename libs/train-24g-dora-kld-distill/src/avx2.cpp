#define DORA_VECTOR_UNIT
#include "kernels.hpp"

namespace dora::detail {

// Compile the same scalar loops with hardware scalar FMA on capable CPUs.
const Kernels& native_scalar() {
    static constexpr auto table = kernels_for<double>();
    return table;
}

const Kernels& vectorized() {
    static constexpr auto table = kernels_for<Four>();
    return table;
}

} // namespace dora::detail
