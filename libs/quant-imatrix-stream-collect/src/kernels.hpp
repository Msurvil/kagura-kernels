#pragma once

#include "imatrix/collector.hpp"

namespace imatrix::detail {

struct BatchState {
    std::size_t width;
    double tokens;
    double* sums;
    double* means;
    double* m2;
    double* peaks;
    ExactSum* exact;
    double* low;
};

void run(BatchState state, std::span<const float> input, Backend backend);
void run(BatchState state, std::span<const std::uint16_t> input, Backend backend);

#ifdef IMATRIX_HAS_AVX2
void run_avx2(BatchState state, std::span<const float> input);
void run_avx2(BatchState state, std::span<const std::uint16_t> input);
#endif

} // namespace imatrix::detail
