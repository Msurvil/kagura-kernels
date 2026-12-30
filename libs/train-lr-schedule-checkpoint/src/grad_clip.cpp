#include "trs/grad_clip.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(TRS_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace trs {
namespace {

bool detect_avx2() noexcept {
#if !defined(TRS_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    constexpr int flags = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((info[2] & flags) != flags || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

double sum_squared_scalar(std::span<const float> g) noexcept {
    double lanes[16]{};
    std::size_t i = 0;
    for (; g.size() - i >= 16; i += 16) {
        for (std::size_t j = 0; j < 16; ++j) {
            const double value = g[i + j];
            lanes[j] += value * value;
        }
    }
    return detail::finish_norm(lanes, g.subspan(i));
}

std::uint64_t recent_clips(const GradStats& s) noexcept {
    std::uint64_t count = 0;
    for (auto bits : s.history) {
        count += static_cast<std::uint64_t>(std::popcount(bits));
    }
    return count;
}

void increment(std::uint64_t& counter) noexcept {
    if (counter != std::numeric_limits<std::uint64_t>::max()) {
        ++counter;
    }
}

} // namespace

bool avx2_available() noexcept {
    static const bool detected = detect_avx2();
    return detected;
}

double global_norm(std::span<const float> gradient, Kernel kernel) noexcept {
#ifdef TRS_HAS_AVX2
    if (kernel == Kernel::Auto && avx2_available()) {
        return std::sqrt(detail::sum_squared_avx2(gradient));
    }
#else
    (void)kernel;
#endif
    return std::sqrt(sum_squared_scalar(gradient));
}

bool valid(const ClipConfig& c) noexcept {
    return c.max_norm >= 0 && std::isfinite(c.max_norm) &&
           c.epsilon >= 0 && std::isfinite(c.epsilon) &&
           c.ema_decay >= 0 && c.ema_decay < 1 &&
           c.spike_factor > 0 && std::isfinite(c.spike_factor) &&
           c.window > 0 && c.window <= 256;
}

bool valid(const GradStats& s) noexcept {
    if (!valid(s.config) || !std::isfinite(s.ema_norm) || s.ema_norm < 0 ||
        (s.accepted == 0 && s.ema_norm != 0) || s.clipped > s.accepted ||
        s.spikes > (s.config.skip_spikes ? s.skipped : s.accepted)) {
        return false;
    }
    const auto used = std::min<std::uint64_t>(s.accepted, s.config.window);
    for (auto i = used; i < 256; ++i) {
        if (s.history[i / 64] & (std::uint64_t{1} << (i % 64))) {
            return false;
        }
    }
    const auto count = recent_clips(s);
    return count <= s.clipped && s.clipped - count <= s.accepted - used;
}

GradClipTracker::GradClipTracker(ClipConfig config) : state_{config} {
    if (!valid(config)) {
        throw std::invalid_argument("invalid clipping configuration");
    }
}

GradClipTracker GradClipTracker::restore(const GradStats& state) {
    if (!valid(state)) {
        throw std::invalid_argument("invalid clipping statistics");
    }
    GradClipTracker tracker(state.config);
    tracker.state_ = state;
    return tracker;
}

ClipResult GradClipTracker::observe(double norm) noexcept {
    auto& s = state_;
    const auto& c = s.config;
    if (!std::isfinite(norm) || norm < 0) {
        increment(s.skipped);
        return {norm, 0, false, true};
    }
    const double denominator = norm + c.epsilon;
    const double coefficient = denominator == 0 ? 1 : std::min(1.0, c.max_norm / denominator);
    // A prefix of all-zero gradients cannot establish a spike threshold.
    // Otherwise skip_spikes would reject every subsequent positive norm.
    const bool spike = s.ema_norm > 0 && norm > c.spike_factor * s.ema_norm;
    if (spike) {
        increment(s.spikes);
        if (c.skip_spikes) {
            increment(s.skipped);
            return {norm, coefficient, true, true};
        }
    }

    s.ema_norm = s.ema_norm == 0 ? norm : std::lerp(norm, s.ema_norm, c.ema_decay);
    const auto index = s.accepted % c.window;
    auto& word = s.history[index / 64];
    const auto mask = std::uint64_t{1} << (index % 64);
    if (coefficient < 1) {
        word |= mask;
        increment(s.clipped);
    } else {
        word &= ~mask;
    }
    increment(s.accepted);
    return {norm, coefficient, spike, false};
}

ClipResult GradClipTracker::clip(std::span<float> gradient, Kernel kernel) noexcept {
    const auto result = observe(global_norm(gradient, kernel));
    if (!result.skip && result.coefficient < 1) {
#ifdef TRS_HAS_AVX2
        if (kernel == Kernel::Auto && avx2_available()) {
            detail::scale_avx2(gradient, result.coefficient);
            return result;
        }
#endif
        for (float& value : gradient) {
            value = static_cast<float>(value * result.coefficient);
        }
    }
    return result;
}

double GradClipTracker::clip_rate() const noexcept {
    const auto used = std::min<std::uint64_t>(state_.accepted, state_.config.window);
    return used == 0 ? 0.0 : static_cast<double>(recent_clips(state_)) / static_cast<double>(used);
}

} // namespace trs
