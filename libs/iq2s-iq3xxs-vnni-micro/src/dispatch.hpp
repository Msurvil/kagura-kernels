#pragma once

#include "iq/micro.hpp"

namespace iq::detail {

using Kernel = void(const MatrixView&, const BlockQ8K*, float*, unsigned, RowMode) noexcept;

Kernel scalar;
Kernel avx2;
Kernel vnni;

} // namespace iq::detail
