// SPDX-License-Identifier: MIT
#include <audio_mel/audio_mel.hpp>
#include "fft_kernel.hpp"

#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>

#if defined(AUDIO_MEL_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace audio_mel {

bool avx2_available() noexcept {
#if !defined(AUDIO_MEL_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int features = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & features) != features || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler's CPUID probe also checks OS support for saving YMM state.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace {

Backend resolve(Backend backend) {
    switch (backend) {
    case Backend::Auto: return avx2_available() ? Backend::AVX2 : Backend::Scalar;
    case Backend::Scalar: return Backend::Scalar;
    case Backend::AVX2:
        if (avx2_available()) {
            return Backend::AVX2;
        }
        break;
    }
    throw std::invalid_argument("requested FFT backend is unavailable");
}

void fft_scalar(std::size_t m, double* re, double* im, const double* wr, const double* wi) {
    for (std::size_t h = 4; h < m; h *= 2) {
        for (std::size_t base = 0; base < m; base += 2 * h) {
            for (std::size_t j = 0; j < h; ++j) {
                const auto a = base + j, b = a + h, t = h - 1 + j;
                const double x = wr[t] * re[b] - wi[t] * im[b];
                const double y = wi[t] * re[b] + wr[t] * im[b];
                re[b] = re[a] - x;
                im[b] = im[a] - y;
                re[a] += x;
                im[a] += y;
            }
        }
    }

    // Z = FFT(even + i * odd). Recover both X[k] and X[m-k] in place
    // from Z[k] and conj(Z[m-k]). The extra slot pairs DC with Nyquist.
    re[m] = re[0];
    im[m] = im[0];
    for (std::size_t k = 0; k < m / 2; ++k) {
        const auto b = m - k, t = m - 1 + k;
        const double er = (re[k] + re[b]) * 0.5;
        const double ei = (im[k] - im[b]) * 0.5;
        const double dr = (re[k] - re[b]) * 0.5;
        const double di = (im[k] + im[b]) * 0.5;
        const double x = wi[t] * dr + wr[t] * di;
        const double y = wi[t] * di - wr[t] * dr;
        re[k] = er + x;
        im[k] = ei + y;
        re[b] = er - x;
        im[b] = y - ei;
    }
    im[m / 2] = -im[m / 2];
}

}  // namespace

FftPlan::FftPlan(std::size_t n, Backend backend) : n_(n), backend_(resolve(backend)) {
    if (n < 64 || n > 4096 || !std::has_single_bit(n)) {
        throw std::invalid_argument("FFT length must be a power of two in [64, 4096]");
    }
    const auto m = n / 2;
    re_.resize(m + 1);
    im_.resize(m + 1);
    reversed_.resize(m);
    for (std::size_t i = 1; i < m; ++i) {
        reversed_[i] = (reversed_[i / 2] >> 1) | ((i & 1) * (m / 2));
    }

    // Each stage starts at h-1. Only the first quarter circle is needed
    // for the final real-spectrum reconstruction.
    wr_.resize(m - 1 + m / 2);
    wi_.resize(wr_.size());
    for (std::size_t h = 4; h <= m; h *= 2) {
        const auto count = h == m ? m / 2 : h;
        for (std::size_t j = 0; j < count; ++j) {
            const double phase = -std::numbers::pi * static_cast<double>(j) / static_cast<double>(h);
            wr_[h - 1 + j] = std::cos(phase);
            wi_[h - 1 + j] = std::sin(phase);
        }
    }
}

void FftPlan::transform(std::span<const double> input, std::size_t output_size) {
    if (input.size() != n_ || output_size != bins()) {
        throw std::invalid_argument("wrong FFT input or output length");
    }
    const auto m = n_ / 2;
    // Fuse bit reversal and the first two radix-2 stages (twiddles 1, -i).
    for (std::size_t i = 0; i < m; i += 4) {
        const auto a = 2 * reversed_[i], b = 2 * reversed_[i + 1];
        const auto c = 2 * reversed_[i + 2], d = 2 * reversed_[i + 3];
        const double ar = input[a] + input[b], ai = input[a + 1] + input[b + 1];
        const double br = input[a] - input[b], bi = input[a + 1] - input[b + 1];
        const double cr = input[c] + input[d], ci = input[c + 1] + input[d + 1];
        const double dr = input[c] - input[d], di = input[c + 1] - input[d + 1];
        re_[i] = ar + cr;
        im_[i] = ai + ci;
        re_[i + 1] = br + di;
        im_[i + 1] = bi - dr;
        re_[i + 2] = ar - cr;
        im_[i + 2] = ai - ci;
        re_[i + 3] = br - di;
        im_[i + 3] = bi + dr;
    }
#if defined(AUDIO_MEL_HAS_AVX2)
    if (backend_ == Backend::AVX2) {
        detail::fft_avx2(m, re_.data(), im_.data(), wr_.data(), wi_.data());
        return;
    }
#endif
    fft_scalar(m, re_.data(), im_.data(), wr_.data(), wi_.data());
}

void FftPlan::rfft(std::span<const double> input, std::span<std::complex<double>> output) {
    transform(input, output.size());
    for (std::size_t k = 0; k < bins(); ++k) {
        output[k] = {re_[k], im_[k]};
    }
}

void FftPlan::rfft_power_spectrum(std::span<const double> input, std::span<double> power) {
    transform(input, power.size());
    for (std::size_t k = 0; k < bins(); ++k) {
        power[k] = re_[k] * re_[k] + im_[k] * im_[k];
    }
}

}  // namespace audio_mel
