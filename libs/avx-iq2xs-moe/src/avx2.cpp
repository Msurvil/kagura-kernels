#include "simd.hpp"

namespace avx_iq2xs::detail {
void avx2(const MatrixView& w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    run_batch(w, x, y, m);
}
} // namespace avx_iq2xs::detail
