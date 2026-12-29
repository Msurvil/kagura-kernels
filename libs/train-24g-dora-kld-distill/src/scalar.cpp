#include "kernels.hpp"

namespace dora::detail {

const Kernels& portable() {
    static constexpr auto table = kernels_for<double>();
    return table;
}

} // namespace dora::detail
