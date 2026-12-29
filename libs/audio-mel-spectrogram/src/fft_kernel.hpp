// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

namespace audio_mel::detail {

// Complete the packed m-point FFT from stage 3 onward, then unpack m+1 bins.
void fft_avx2(std::size_t m, double* re, double* im, const double* wr, const double* wi);

}  // namespace audio_mel::detail
