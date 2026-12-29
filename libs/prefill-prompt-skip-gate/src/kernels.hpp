#pragma once

#include "prompt_skip/salience.hpp"

namespace prompt_skip::detail {

void validate_weights(Weights weights);
Backend resolve_backend(Backend backend);

// The caller supplies validated coefficients, a resolved backend and a subrange
// of [0, length). Enabled matrices still describe the full prompt.
void score_range(const Features& features, Weights weights, std::size_t length,
                 std::size_t first, std::span<double> scores, Backend backend);

double entropy(const Features& features, std::size_t row);
void scalar_scores(const Features& features, Weights weights, std::size_t first,
                   std::span<double> scores);
#ifdef PROMPT_SKIP_HAS_AVX2
void avx2_scores(const Features& features, Weights weights, std::size_t first,
                 std::span<double> scores);
#endif

} // namespace prompt_skip::detail
