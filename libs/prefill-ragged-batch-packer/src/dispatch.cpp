#include "kernels.hpp"

#include <cmath>
#include <limits>

#if defined(RAGGED_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ragged {
namespace {

bool detect_avx2() noexcept {
#if !defined(RAGGED_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool valid_scale(float scale) noexcept {
    return scale > 0.0f && std::isfinite(scale);
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

namespace detail {

status prepare(flow mode, operation op, std::span<const index> cu, std::size_t width,
               std::size_t max_len, std::size_t inputs, std::size_t outputs,
               options opt, kernel& run) noexcept {
    if (cu.empty() || cu.front() != 0) return status::invalid_offsets;
    if (width == 0) return status::invalid_shape;

    const auto batch = cu.size() - 1;
    const bool padded = mode == flow::pack || mode == flow::unpack;
    for (std::size_t b = 0; b < batch; ++b) {
        if (cu[b + 1] < cu[b]) return status::invalid_offsets;
        if (padded && static_cast<std::size_t>(cu[b + 1] - cu[b]) > max_len) {
            return status::invalid_shape;
        }
    }

    const bool packing = mode == flow::pack || mode == flow::gather;
    const auto total = static_cast<std::size_t>(cu.back());
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    if (total > limit / width) return status::overflow;
    std::size_t outer_count = batch; // For scatter/gather this counts views.
    if (padded || mode == flow::last) {
        const auto rows = padded ? max_len : std::size_t{1};
        if (batch != 0 && rows > limit / width / batch) return status::overflow;
        outer_count = batch * rows * width;
    }
    if ((packing ? outputs : inputs) < total * width ||
        (packing ? inputs : outputs) < outer_count) {
        return status::buffer_too_short;
    }

    if (op == operation::encode_fp8 || op == operation::decode_fp8) {
        if (opt.row_scales.empty()) {
            if (!valid_scale(opt.scale)) return status::invalid_scale;
        } else {
            if (opt.row_scales.size() < total) return status::buffer_too_short;
            if (mode == flow::last) {
                // Even validation must stay independent of the number of packed tokens.
                for (std::size_t b = 0; b < batch; ++b) {
                    if (cu[b] != cu[b + 1] &&
                        !valid_scale(opt.row_scales[static_cast<std::size_t>(cu[b + 1] - 1)])) {
                        return status::invalid_scale;
                    }
                }
            } else {
                for (float scale : opt.row_scales.first(total)) {
                    if (!valid_scale(scale)) return status::invalid_scale;
                }
            }
        }
    }

    auto engine = opt.engine;
    if (engine == backend::automatic) {
        engine = avx2_available() ? backend::avx2 : backend::scalar;
    }
    if (engine == backend::scalar) {
        run = scalar_kernel(op);
        return status::ok;
    }
#ifdef RAGGED_HAS_AVX2
    if (engine == backend::avx2 && avx2_available()) {
        run = avx2_kernel(op);
        return status::ok;
    }
#endif
    return status::unsupported_backend;
}

} // namespace detail
} // namespace ragged
