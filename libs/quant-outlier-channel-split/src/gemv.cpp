#include "detail.hpp"

#if defined(OCS_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ocs {
namespace {

#ifdef OCS_HAVE_AVX2
bool probe_avx2() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int features = (1 << 27) | (1 << 28); // OSXSAVE and AVX
    if ((regs[2] & features) != features || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}
#endif

template<int Bits>
void gemv_scalar(const PackedWeights& w, std::span<const float> out,
                 std::span<const float> bulk, std::span<float> y) noexcept {
    for (std::size_t i = 0; i < w.rows(); ++i) {
        float lanes[8]{};
        for (std::size_t j = 0; j < out.size(); ++j) {
            const auto code = w.outliers()[i * out.size() + j];
            const float value = detail::decode_outlier(code, w.format().outlier);
            lanes[j % 8] += value * out[j];
        }
        if (!bulk.empty()) {
            const auto* codes = w.codes().data() + i * w.bytes_per_row();
            const auto* scales = w.scales().data() + i * w.blocks_per_row();
            for (std::size_t j = 0; j < bulk.size(); ++j) {
                const auto scale = scales[j / PackedWeights::block_size];
                lanes[j % 8] += detail::decode_bulk<Bits>(codes, j, scale) * bulk[j];
            }
        }
        y[i] = detail::reduce(lanes);
    }
}

} // namespace

bool avx2_available() noexcept {
#ifdef OCS_HAVE_AVX2
    static const bool supported = probe_avx2();
    return supported;
#else
    return false;
#endif
}

void split_gemv(const PackedWeights& w, std::span<const float> out,
                std::span<const float> bulk, std::span<float> y, Kernel kernel) {
    if (!w.channels().columns() || out.size() != w.channels().outlier_indices().size() ||
        bulk.size() != w.channels().bulk_indices().size() || y.size() != w.rows() ||
        detail::overlaps(out, y) || detail::overlaps(bulk, y))
        throw std::invalid_argument("incompatible or overlapping GEMV spans");
    if (kernel == Kernel::automatic) kernel = avx2_available() ? Kernel::avx2 : Kernel::scalar;
    if (kernel == Kernel::avx2) {
#ifdef OCS_HAVE_AVX2
        if (avx2_available()) return detail::gemv_avx2(w, out, bulk, y);
#endif
        throw std::runtime_error("AVX2 kernel unavailable");
    }
    if (kernel != Kernel::scalar) throw std::invalid_argument("unknown GEMV kernel");
    if (w.format().bulk == BulkFormat::q4) gemv_scalar<4>(w, out, bulk, y);
    else gemv_scalar<2>(w, out, bulk, y);
}

} // namespace ocs
