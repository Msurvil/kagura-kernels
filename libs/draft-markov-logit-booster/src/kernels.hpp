#pragma once

#include "draft_markov/counter.hpp"

namespace draft_markov::detail {

using Input = std::span<const float>;
using Output = std::span<float>;
using Ids = std::span<const Token>;

struct Fusion {
    float offset;
    float beta;
    double log_floor;

    // Combine the two log terms in double before rounding the bias to float.
    float correction(double log_delta) const noexcept {
        return static_cast<float>(beta * (log_floor + log_delta));
    }
};

struct Kernels {
    float (*maximum)(Input) noexcept;
    void (*shift)(Input, Output, float) noexcept;
    void (*candidates)(Input, Output, Ids, const SparseBias&, Fusion) noexcept;
    void (*normalize)(Output, float) noexcept;
};

#ifdef DRAFT_MARKOV_AVX2
extern const Kernels avx2_kernels;
#endif

} // namespace draft_markov::detail
