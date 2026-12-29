// SPDX-License-Identifier: MIT
// Run the VNNI data layout on AVX2 machines, replacing only the four-byte dot.
#define IQ3S_USE_VNNI
#include "../src/simd.hpp"

void check_vnni_lanes(iq3s::MatrixView w, const iq3s::BlockQ8K* x, std::size_t m, float* y) noexcept {
    iq3s::detail::dispatch_batch(w, x, m, y);
}
