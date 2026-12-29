#pragma once

#include "ragged/pack.hpp"

namespace ragged::detail {
kernel scalar_kernel(operation op) noexcept;
kernel avx2_kernel(operation op) noexcept;
} // namespace ragged::detail
