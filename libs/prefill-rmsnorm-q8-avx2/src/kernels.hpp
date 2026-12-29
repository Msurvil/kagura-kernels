#pragma once

#include <rmsnorm_q8/rmsnorm_q8.hpp>

namespace rmsnorm_q8::detail {

// Only enter these functions after checking host support in the baseline TU.
template<class Input>
void run_fused(Shape, const Input*, const float*, Block*) noexcept;
template<class Input>
void run_unfused(Shape, const Input*, const float*, Block*, float*) noexcept;

} // namespace rmsnorm_q8::detail
