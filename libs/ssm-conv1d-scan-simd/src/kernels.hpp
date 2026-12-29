// SPDX-License-Identifier: MIT
#pragma once

#include "ssm_scan.hpp"

namespace ssm_scan::detail {

// Shape and feature checks are complete before entering a kernel.
struct Kernels {
    void (*conv)(const Conv1d&, float*, const float*, float*, std::size_t) noexcept;
    void (*recurrence)(const Recurrence&, float*, const float*, float*) noexcept;
    void (*delta)(const GatedDelta&, float*, float*) noexcept;
};

extern const Kernels scalar;
#ifdef SSM_SCAN_HAS_AVX2
extern const Kernels avx2;
#endif

} // namespace ssm_scan::detail
