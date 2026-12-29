#pragma once

#include <mxfp4/mxfp4.hpp>

#include <algorithm>
#include <cmath>

namespace mxfp4::detail {
// Keep helper instantiations local. The two translation units target
// different instruction sets, even when a template has the same arguments.
namespace {

using Codes = std::array<std::uint8_t, block_size>;
inline constexpr std::array<float, 7> midpoints{0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5};

// For a positive normal number m * 2^k, 1 <= m < 2, the scale exponent
// is k-2 through m=1.5 inclusive and k-1 above it. All binary64 subnormals
// are below the first representable scale.
constexpr int absmax_exponent(double maximum) noexcept {
    if (maximum == 0) return 0;
    const auto bits = std::bit_cast<std::uint64_t>(maximum);
    const int k = static_cast<int>(bits >> 52) - 1023;
    const auto fraction = bits & ((std::uint64_t{1} << 52) - 1);
    return std::clamp(k - 2 + (fraction > (std::uint64_t{1} << 51)), -127, 127);
}

constexpr std::uint8_t biased(int exponent) noexcept {
    return static_cast<std::uint8_t>(exponent + 127);
}

inline void pack_scalar(const Codes& codes, Block& block) noexcept {
    for (std::size_t j = 0; j < block.data.size(); ++j) {
        block.data[j] = static_cast<std::uint8_t>(codes[2*j] | (codes[2*j+1] << 4));
    }
}

// The first word is random-access SplitMix64. Each draw has its own
// continuation stream for comparisons requiring additional random bits.
inline std::uint64_t random_word(std::uint64_t state) noexcept {
    state = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
    state = (state ^ (state >> 27)) * 0x94d049bb133111ebULL;
    return state ^ (state >> 31);
}

// Compare a uniform binary fraction to offset / gap one word at a time.
// gap is a power of two. Keep the fractional remainder instead of rounding
// the probability to a multiple of 2^-64, even for subnormal inputs.
inline bool round_up(double offset, double gap, std::uint64_t state) noexcept {
    while (offset > 0) {
        const auto word = random_word(state);
        state += 0xd1b54a32d192ed03ULL;
        if (gap > 0x1p64 && offset < 1) {
            if (word != 0) return false;
            gap *= 0x1p-64;
            continue;
        }
        const double threshold = offset * (0x1p64 / gap);
        // Almost every comparison is decided by the high word. Avoid a
        // full unsigned 64-bit floating-point conversion in that case.
        const auto high = static_cast<std::uint32_t>(threshold * 0x1p-32);
        if ((word >> 32) != high) return (word >> 32) < high;
        const auto whole = static_cast<std::uint64_t>(threshold);
        if (word != whole) return word < whole;
        offset = threshold - static_cast<double>(whole);
        gap = 1;
    }
    return false;
}

template<class T>
void stochastic(const T* x, double scale, std::uint64_t seed, std::uint64_t index,
                Codes& codes) noexcept {
    constexpr std::uint64_t step = 0x9e3779b97f4a7c15ULL;
    std::uint64_t state = seed + step * (index * block_size + 1);
    for (std::size_t i = 0; i < block_size; ++i, state += step) {
        const double a = std::abs(static_cast<double>(x[i]));
        // The nearest code is always one endpoint of the enclosing interval.
        unsigned lo = codes[i] & 7;
        lo -= magnitudes[lo] * scale > a;
        if (lo < 7) {
            const double lower = magnitudes[lo] * scale;
            const double gap = magnitudes[lo + 1] * scale - lower;
            if (round_up(a - lower, gap, state)) ++lo;
        }
        codes[i] = static_cast<std::uint8_t>(lo | (codes[i] & 8));
    }
}

// Reduce the same four partial sums in the same order in both kernels.
using Gains = std::array<double, 4>;

inline bool positive(const Gains& g) noexcept {
    return (g[0] + g[1]) + (g[2] + g[3]) > 0;
}

// A finite binary64 weight can make the product overflow or underflow.
// In that case accumulate relative to the largest contributing exponent.
inline bool scaled_improvement(const double* x, const double* weights,
                               const Codes& best, double old_scale,
                               const Codes& trial, double new_scale) noexcept {
    std::array<double, block_size> terms{};
    std::array<int, block_size> exponents{};
    int largest = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < block_size; ++i) {
        const double a = magnitudes[best[i] & 7] * old_scale;
        const double b = magnitudes[trial[i] & 7] * new_scale;
        const double w = weights ? weights[i] : 1;
        const double d = std::abs(x[i]) - (a + b) * 0.5;
        if (a == b || w == 0 || d == 0) continue;
        int ew, ed, eq;
        terms[i] = std::frexp(b - a, &eq) * std::frexp(d, &ed) * std::frexp(w, &ew);
        exponents[i] = ew + ed + eq;
        largest = std::max(largest, exponents[i]);
    }
    Gains gains{};
    for (std::size_t i = 0; i < block_size; ++i) {
        if (terms[i] != 0) gains[i % 4] += std::ldexp(terms[i], exponents[i] - largest);
    }
    return positive(gains);
}

// Half the reduction in squared error is (b-a)*(|x|-(a+b)/2).
// Subtract per lane before accumulating so identical errors, including
// very large outliers, cancel exactly. The sign is common to both codes.
template<class T>
bool scalar_improvement(const T* x, const T* weights, const Codes& best, double old_scale,
                        const Codes& trial, double new_scale) noexcept {
    Gains gains{};
    for (std::size_t i = 0; i < block_size; ++i) {
        const double a = magnitudes[best[i] & 7] * old_scale;
        const double b = magnitudes[trial[i] & 7] * new_scale;
        const double weight = weights ? weights[i] : 1;
        if (a == b || weight == 0) continue;
        const double distance = std::abs(static_cast<double>(x[i])) - (a + b) * 0.5;
        if constexpr (std::is_same_v<T, double>) {
            // |b-a| < 2^130. Reserve room for the product and a 32-lane sum.
            if (weight < 0x1p-640 || weight > 0x1p640 || distance > 0x1p240)
                return scaled_improvement(x, weights, best, old_scale, trial, new_scale);
        }
        gains[i % 4] += (b - a) * distance * weight;
    }
    return positive(gains);
}

template<class Kernel, class T>
void encode_blocks(const T* input, Block* output, std::size_t count, Options options,
                   const T* weights) noexcept {
    for (std::size_t j = 0; j < count; ++j) {
        const T* x = input + block_size * j;
        Block& block = output[j];
        const double maximum = Kernel::maximum(x);
        if (!std::isfinite(maximum)) {
            block = Block{nan_scale, {}};
            continue;
        }

        const int base = absmax_exponent(maximum);
        block.scale = biased(base);
        Codes best;
        Kernel::nearest(x, scale_value(block.scale), best);
        if (options.mode == Mode::StochasticRounding) {
            stochastic(x, scale_value(block.scale), options.seed, options.first_block + j, best);
        } else if (options.mode != Mode::AbsMax) {
            const T* w = weights ? weights + block_size * j : nullptr;
            for (int e : {base - 1, base + 1}) {
                if (e < -127 || e > 127) continue;
                Codes trial;
                const double scale = scale_value(biased(e));
                Kernel::nearest(x, scale, trial);
                if (Kernel::improves(x, w, best, scale_value(block.scale), trial, scale)) {
                    best = trial;
                    block.scale = biased(e);
                }
            }
        }
        Kernel::pack(best, block);
    }
}

} // namespace

#ifdef MXFP4_HAS_AVX2
template<class T>
void avx_encode(const T*, Block*, std::size_t, Options, const T*) noexcept;

template<class T>
void avx_decode(const Block*, T*, std::size_t) noexcept;
#endif

} // namespace mxfp4::detail
