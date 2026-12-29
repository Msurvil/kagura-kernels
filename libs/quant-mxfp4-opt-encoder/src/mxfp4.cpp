#include "core.hpp"

#if defined(MXFP4_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mxfp4 {
namespace {

bool detect_avx2() noexcept {
#if !defined(MXFP4_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int cpu[4]{};
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return false;
    __cpuidex(cpu, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((cpu[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool select_backend(Backend backend, bool& vectorize) noexcept {
    switch (backend) {
    case Backend::Auto: vectorize = avx2_available(); return true;
    case Backend::Scalar: vectorize = false; return true;
    case Backend::Avx2: vectorize = true; return avx2_available();
    default: return false;
    }
}

struct Scalar {
    template<class T>
    static double maximum(const T* x) noexcept {
        T peak = 0;
        for (std::size_t i = 0; i < block_size; ++i) {
            if (!std::isfinite(x[i])) return x[i];
            peak = std::max(peak, std::abs(x[i]));
        }
        return peak;
    }

    template<class T>
    static void nearest(const T* x, double scale, detail::Codes& codes) noexcept {
        for (std::size_t i = 0; i < block_size; ++i) {
            const double a = std::abs(static_cast<double>(x[i]));
            unsigned code = 0;
            for (unsigned k = 0; k < detail::midpoints.size(); ++k) {
                const double boundary = scale * detail::midpoints[k];
                // At a midpoint select the even code.
                code += a > boundary || (a == boundary && (k & 1));
            }
            codes[i] = static_cast<std::uint8_t>(code | (std::signbit(x[i]) ? 8 : 0));
        }
    }

    template<class T>
    static bool improves(const T* x, const T* w, const detail::Codes& best, double old_scale,
                         const detail::Codes& trial, double new_scale) noexcept {
        return detail::scalar_improvement(x, w, best, old_scale, trial, new_scale);
    }

    static void pack(const detail::Codes& codes, Block& block) noexcept {
        detail::pack_scalar(codes, block);
    }
};

template<class T>
bool encode_impl(std::span<const T> values, std::span<Block> blocks, Options options,
                 std::span<const T> weights) noexcept {
    if (values.size() % block_size || values.size() / block_size != blocks.size()) return false;
    bool vectorize;
    if (!select_backend(options.backend, vectorize)) return false;
    switch (options.mode) {
    case Mode::ImportanceWeighted:
        if (weights.size() != values.size()) return false;
        for (T weight : weights) {
            if (!std::isfinite(weight) || weight < 0) return false;
        }
        break;
    case Mode::AbsMax:
    case Mode::MseOptimal:
    case Mode::StochasticRounding:
        if (!weights.empty()) return false;
        break;
    default: return false;
    }

    const T* w = weights.empty() ? nullptr : weights.data();
#ifdef MXFP4_HAS_AVX2
    if (vectorize) {
        detail::avx_encode(values.data(), blocks.data(), blocks.size(), options, w);
        return true;
    }
#endif
    detail::encode_blocks<Scalar>(values.data(), blocks.data(), blocks.size(), options, w);
    return true;
}

template<class T>
bool decode_impl(std::span<const Block> blocks, std::span<T> values, Backend backend) noexcept {
    if (values.size() % block_size || values.size() / block_size != blocks.size()) return false;
    bool vectorize;
    if (!select_backend(backend, vectorize)) return false;
#ifdef MXFP4_HAS_AVX2
    if (vectorize) {
        detail::avx_decode(blocks.data(), values.data(), blocks.size());
        return true;
    }
#endif
    T* out = values.data();
    for (const Block& block : blocks) {
        if (block.scale == nan_scale) {
            std::fill_n(out, block_size, std::numeric_limits<T>::quiet_NaN());
        } else {
            const T scale = static_cast<T>(scale_value(block.scale));
            for (std::size_t i = 0; i < block_size; ++i) {
                const auto code = block.code(i);
                const T a = scale * magnitudes[code & 7];
                out[i] = (code & 8) ? -a : a;
            }
        }
        out += block_size;
    }
    return true;
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

bool encode(std::span<const float> values, std::span<Block> blocks, Options options,
            std::span<const float> weights) noexcept {
    return encode_impl(values, blocks, options, weights);
}

bool encode(std::span<const double> values, std::span<Block> blocks, Options options,
            std::span<const double> weights) noexcept {
    return encode_impl(values, blocks, options, weights);
}

bool decode(std::span<const Block> blocks, std::span<float> values, Backend backend) noexcept {
    return decode_impl(blocks, values, backend);
}

bool decode(std::span<const Block> blocks, std::span<double> values, Backend backend) noexcept {
    return decode_impl(blocks, values, backend);
}

} // namespace mxfp4
