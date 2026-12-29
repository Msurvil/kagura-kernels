// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp8/gemv.hpp>

namespace mxfp8::detail {

bool valid(const Problem& p, bool vectorized) noexcept;
bool valid_workspace(const Problem& p, float* workspace, std::size_t count) noexcept;

} // namespace mxfp8::detail
