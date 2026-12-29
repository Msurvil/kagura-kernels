#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#if defined(QMSE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace qmse {

bool avx2_available() noexcept {
#if !defined(QMSE_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool available = [] {
        int info[4]{};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 1, 0);
        constexpr int avx_osxsave = (1 << 28) | (1 << 27);
        if ((info[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
            return false;
        }
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
    return available;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

int Quantizer::encode(float value) const noexcept {
    if (scale == 0.0 || std::isnan(value)) return 0;
    if (value <= clip_lo) return code_min;
    if (value >= clip_hi) return code_max;
    const double code = std::nearbyint((static_cast<double>(value) - offset) / scale);
    return static_cast<int>(std::clamp(code, double(code_min), double(code_max)));
}

double Quantizer::decode(int code) const noexcept {
    if (scale == 0.0) return offset;
    if (code <= code_min) return clip_lo;
    if (code >= code_max) return clip_hi;
    return offset + scale * code;
}

namespace detail {
namespace {

// Both kernels sum four interleaved subsequences and use the same final tree.
double reduce(const double (&lanes)[4]) noexcept {
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

template<bool Weighted>
Sums scalar_sums(const Group& group, const Quantizer& quantizer) noexcept {
    double error[4]{}, dot[4]{}, norm_q[4]{};
    for (std::size_t i = 0; i < group.values.size(); ++i) {
        const float value = group.values[i];
        const double x = value;
        const double q = quantizer.decode(quantizer.encode(value));
        const double w = Weighted ? group.importance[i] : 1.0;
        const double delta = x - q;
        error[i % 4] += w * (delta * delta);
        dot[i % 4] += w * (x * q);
        norm_q[i % 4] += w * (q * q);
    }
    return {reduce(error), reduce(dot), reduce(norm_q)};
}

bool valid_options(const Options& o) noexcept {
    return (o.bits == 2 || o.bits == 3 || o.bits == 4 || o.bits == 8) &&
           (o.mode == Mode::symmetric || o.mode == Mode::asymmetric) &&
           (o.method == Method::golden_section || o.method == Method::brent) &&
           (o.backend == Backend::automatic || o.backend == Backend::scalar ||
            o.backend == Backend::avx2) &&
           o.p_min >= 0.0 && o.p_min <= 1.0 &&
           o.cosine_weight >= 0.0 && o.cosine_weight <= 1.0 &&
           o.tolerance > 0.0 && std::isfinite(o.tolerance) &&
           o.grid_intervals >= 1 && o.grid_intervals <= 4096 &&
           o.max_iterations >= 1 && o.max_iterations <= 256;
}

Quantizer make_quantizer(const Group& group, const Options& o, double p) noexcept {
    if (o.mode == Mode::symmetric) {
        const int bound = (1 << (o.bits - 1)) - 1;
        const double clip = p * std::max(-group.minimum, group.maximum);
        return {-clip, clip, clip / bound, 0.0, -bound, bound};
    }

    // Keep the point closest to zero fixed, including for one-sided groups.
    const double anchor = std::clamp(0.0, group.minimum, group.maximum);
    const double lo = anchor + p * (group.minimum - anchor);
    const double hi = anchor + p * (group.maximum - anchor);
    const int levels = (1 << o.bits) - 1;
    return {lo, hi, (hi - lo) / levels, lo, 0, levels};
}

} // namespace

Status prepare(Group& group, std::span<const float> values,
               std::span<const float> importance, const Options& o) noexcept {
    const auto n = values.size();
    if (n != 32 && n != 64 && n != 128 && n != 256) return Status::invalid_size;
    if (!valid_options(o)) return Status::invalid_options;
    if (!importance.empty() && importance.size() != n) return Status::invalid_importance;
    if (o.backend == Backend::avx2 && !avx2_available()) return Status::backend_unavailable;

    group.values = values;
    group.importance = importance;
    group.minimum = group.maximum = values[0];
    double weights[4]{}, norm_x[4]{};
    for (std::size_t i = 0; i < n; ++i) {
        const double x = values[i];
        const double w = importance.empty() ? 1.0 : importance[i];
        if (!std::isfinite(x)) return Status::invalid_input;
        if (!std::isfinite(w) || w < 0.0) return Status::invalid_importance;
        group.minimum = std::min(group.minimum, x);
        group.maximum = std::max(group.maximum, x);
        weights[i % 4] += w;
        norm_x[i % 4] += w * (x * x);
    }
    group.weight = reduce(weights);
    group.norm_x = reduce(norm_x);
    group.backend = Backend::scalar;
    group.kernel = importance.empty() ? scalar_sums<false> : scalar_sums<true>;
#ifdef QMSE_HAS_AVX2
    if (o.backend != Backend::scalar && avx2_available()) {
        group.backend = Backend::avx2;
        group.kernel = avx2_sums;
    }
#endif
    return Status::ok;
}

Trial score(const Group& group, const Options& o, double ratio) noexcept {
    Trial trial;
    trial.ratio = ratio;
    trial.quantizer = make_quantizer(group, o, ratio);
    if (group.weight == 0.0) return trial;

    const Sums sums = group.kernel(group, trial.quantizer);
    trial.mse = sums.error / group.weight;
    if (sums.error != 0.0) {
        if (group.norm_x == 0.0 || sums.norm_q == 0.0) {
            trial.cosine = 0.0;
        } else {
            const double norm = std::sqrt(group.norm_x) * std::sqrt(sums.norm_q);
            trial.cosine = std::clamp(sums.dot / norm, -1.0, 1.0);
        }
    }
    trial.objective = (1.0 - o.cosine_weight) * trial.mse +
                      o.cosine_weight * (1.0 - trial.cosine);
    return trial;
}

} // namespace detail

Evaluation evaluate(std::span<const float> values, double ratio, const Options& options,
                    std::span<const float> importance) noexcept {
    if (!(ratio >= 0.0 && ratio <= 1.0)) {
        return {Status::invalid_ratio, Backend::automatic, {}};
    }
    detail::Group group{};
    const Status status = detail::prepare(group, values, importance, options);
    if (status != Status::ok) return {status, Backend::automatic, {}};
    return {status, group.backend, detail::score(group, options, ratio)};
}

} // namespace qmse
