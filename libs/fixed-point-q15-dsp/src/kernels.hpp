// SPDX-License-Identifier: MIT
#pragma once

#include "q15_dsp.hpp"

namespace q15_dsp::detail {

using Dot = std::int64_t(const q15_t*, const q15_t*, std::size_t) noexcept;
using Fir = void(const q15_t*, const q15_t*, q15_t*, std::size_t, std::size_t, bool) noexcept;
using Biquad = void(const BiquadCoefficients&, BiquadState&, const q15_t*, q15_t*, std::size_t) noexcept;

Dot dot_scalar;
Fir fir_scalar;
Biquad biquad_scalar;
#ifdef Q15_DSP_HAS_AVX2
Dot dot_avx2;
Fir fir_avx2;
Biquad biquad_avx2;
#endif

inline q15_t feedback(const BiquadCoefficients& c, BiquadState& s, std::int64_t feed) noexcept {
    const auto y = from_q30(feed - static_cast<std::int32_t>(c.a1) * s.y1
                                 - static_cast<std::int32_t>(c.a2) * s.y2);
    s.y2 = s.y1;
    s.y1 = y;
    return y;
}

} // namespace q15_dsp::detail
