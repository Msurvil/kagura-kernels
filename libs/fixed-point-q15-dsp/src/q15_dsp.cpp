// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <cstring>
#include <numbers>
#include <stdexcept>
#if defined(Q15_DSP_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace q15_dsp {
namespace {

// Q23 quarter wave, including both endpoints. Generate at compile time so
// the signal path needs neither floating-point operations nor libm.
constexpr auto quarter_wave = [] {
    std::array<std::uint32_t, 257> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        const double x = static_cast<double>(i) * (std::numbers::pi / 512.0);
        double term = x;
        double sum = x;
        for (int n = 2; n <= 20; n += 2) {
            term *= -x * x / (n * (n + 1));
            sum += term;
        }
        table[i] = static_cast<std::uint32_t>(sum * (1 << 23) + 0.5);
    }
    return table;
}();

#ifdef Q15_DSP_HAS_AVX2
bool cpu_has_avx2() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include the OS check for enabled XMM/YMM state.
    return __builtin_cpu_supports("avx2");
#endif
}
#endif

struct Kernels {
    detail::Dot* dot;
    detail::Fir* fir;
    detail::Biquad* biquad;
};

const Kernels& kernels(Backend requested) noexcept {
#ifdef Q15_DSP_HAS_AVX2
    static constexpr Kernels avx2{detail::dot_avx2, detail::fir_avx2, detail::biquad_avx2};
    if (resolve_backend(requested) == Backend::AVX2) return avx2;
#else
    (void)requested;
#endif
    static constexpr Kernels scalar{detail::dot_scalar, detail::fir_scalar, detail::biquad_scalar};
    return scalar;
}

void check_length(std::size_t length) {
    // No single Q15 product has magnitude greater than 2^30.
    if (length > (INT64_MAX >> 30)) throw std::length_error("Q30 sum may exceed int64_t");
}

void check_equal(std::size_t a, std::size_t b) {
    if (a != b) throw std::invalid_argument("span lengths must match");
}

} // namespace

q15_t q15_sin(std::uint16_t phase) noexcept {
    const unsigned within = phase & 0x3fffu;
    const unsigned x = (phase & 0x4000u) ? 16384u - within : within;
    // Keep x = 16384 on the final segment, with interpolation weight 64.
    const unsigned i = std::min(x >> 6, 255u);
    const unsigned fraction = x - i * 64;
    const auto scaled = quarter_wave[i] * (64 - fraction) + quarter_wave[i + 1] * fraction;
    const auto magnitude = static_cast<std::int32_t>((scaled + 8192u) >> 14);
    return detail::saturate_q15((phase & 0x8000u) ? -magnitude : magnitude);
}

q15_t q15_cos(std::uint16_t phase) noexcept {
    return q15_sin(static_cast<std::uint16_t>(phase + 0x4000u));
}

Backend resolve_backend(Backend requested) noexcept {
#ifdef Q15_DSP_HAS_AVX2
    if (requested != Backend::Scalar) {
        static const bool supported = cpu_has_avx2();
        if (supported) return Backend::AVX2;
    }
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

namespace detail {

std::int64_t dot_scalar(const q15_t* a, const q15_t* b, std::size_t length) noexcept {
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < length; ++i) {
        sum += static_cast<std::int32_t>(a[i]) * b[i];
    }
    return sum;
}

void fir_scalar(const q15_t* window, const q15_t* taps, q15_t* out,
                std::size_t length, std::size_t count, bool) noexcept {
    for (std::size_t i = 0; i < length; ++i) {
        out[i] = from_q30(dot_scalar(window + i, taps, count));
    }
}

void biquad_scalar(const BiquadCoefficients& c, BiquadState& s,
                   const q15_t* in, q15_t* out, std::size_t length) noexcept {
    for (std::size_t i = 0; i < length; ++i) {
        const q15_t x = in[i];
        const auto feed = static_cast<std::int64_t>(c.b0) * x
                        + static_cast<std::int32_t>(c.b1) * s.x1
                        + static_cast<std::int32_t>(c.b2) * s.x2;
        s.x2 = s.x1;
        s.x1 = x;
        out[i] = feedback(c, s, feed);
    }
}

} // namespace detail

std::int64_t dot_q15_q15(std::span<const q15_t> a, std::span<const q15_t> b, Backend backend) {
    check_equal(a.size(), b.size());
    check_length(a.size());
    return kernels(backend).dot(a.data(), b.data(), a.size());
}

void cross_correlate_q15(std::span<const q15_t> signal, std::span<const q15_t> pattern,
                         std::span<std::int64_t> output, Backend backend) {
    if (pattern.empty() || pattern.size() > signal.size()) {
        throw std::invalid_argument("pattern must be nonempty and fit in signal");
    }
    check_equal(output.size(), signal.size() - pattern.size() + 1);
    check_length(pattern.size());
    const auto dot = kernels(backend).dot;
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = dot(signal.data() + i, pattern.data(), pattern.size());
    }
}

FirState::FirState(std::span<const q15_t> taps) : count_(taps.size()) {
    if (count_ == 0 || count_ > max_taps) {
        throw std::invalid_argument("FIR requires 1..256 taps");
    }
    std::reverse_copy(taps.begin(), taps.end(), reversed_.begin());
    std::int32_t norm = 0;
    for (const std::int32_t t : taps) norm += t < 0 ? -t : t;
    // Every partial sum and the final rounding bias must fit in signed 32 bits.
    fits_i32_ = norm <= 65535;
}

void FirState::reset() noexcept {
    offset_ = 0;
    std::fill_n(delay_.begin(), count_ - 1, q15_t{0});
}

void fir_filter_q15(FirState& state, std::span<const q15_t> input, std::span<q15_t> output,
                    Backend backend) {
    check_equal(input.size(), output.size());
    const auto fir = kernels(backend).fir;
    const auto history = state.count_ - 1;
    // Retain contiguous windows across small calls. Compact only once per block.
    while (!input.empty()) {
        if (state.offset_ == FirState::block_size) {
            std::memmove(state.delay_.data(), state.delay_.data() + state.offset_,
                         history * sizeof(q15_t));
            state.offset_ = 0;
        }
        const auto n = std::min(input.size(), FirState::block_size - state.offset_);
        auto* window = state.delay_.data() + state.offset_;
        std::memcpy(window + history, input.data(), n * sizeof(q15_t));
        fir(window, state.reversed_.data(), output.data(), n, state.count_, state.fits_i32_);
        state.offset_ += n;
        input = input.subspan(n);
        output = output.subspan(n);
    }
}

void biquad_iir_q15(const BiquadCoefficients& coeff, BiquadState& state,
                    std::span<const q15_t> input, std::span<q15_t> output, Backend backend) {
    check_equal(input.size(), output.size());
    kernels(backend).biquad(coeff, state, input.data(), output.data(), input.size());
}

} // namespace q15_dsp
