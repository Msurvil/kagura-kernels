// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "iq1s_moe/activations.hpp"
#include "iq1s_moe/iq1s.hpp"

#include <cstddef>

namespace iq1s_moe {

[[nodiscard]] float dot_iq1s_avx2(const IQ1SBlock *blocks, std::size_t block_count,
                                  const float *input) noexcept;
[[nodiscard]] float dot_iq1s_vnni(const IQ1SBlock *blocks, std::size_t block_count,
                                  const Int8ActivationBlock *activations) noexcept;
void quantize_with_maximum(const float *input, float maximum, Int8ActivationBlock &output) noexcept;
void quantize_activations_avx2(const float *input, std::size_t block_count,
                               Int8ActivationBlock *output) noexcept;

} // namespace iq1s_moe
