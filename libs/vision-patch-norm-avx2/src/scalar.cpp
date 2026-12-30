#include "scalar.hpp"

namespace vision_patch_norm::detail {

Kernel scalar_kernel(bool bf16) noexcept {
    return bf16 ? scalar_row<BFloat16> : scalar_row<float>;
}

} // namespace vision_patch_norm::detail
