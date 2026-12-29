#pragma once

#include <vnni_iq/gemv.hpp>
#include "codebooks.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <type_traits>

namespace oracle {
using namespace vnni_iq;

// Arithmetic binary16 conversion, independent of the kernel's bit construction.
inline double half(std::uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const double fraction = bits & 1023;
    double v;
    if (exponent == 31) {
        v = fraction ? std::numeric_limits<double>::quiet_NaN()
                     : std::numeric_limits<double>::infinity();
    } else {
        v = exponent == 0 ? std::ldexp(fraction, -24) : std::ldexp(1024 + fraction, exponent - 25);
    }
    return (bits & 0x8000) ? -v : v;
}

// Element-wise dequantization using the original floating-point group
// factors. Only the magnitude codebook data is shared with the library.
inline double weight(const iq2_s& w, unsigned k) {
    const unsigned group = k / 8;
    const unsigned top = (w.qh[k / 32] >> (2 * (group % 4))) & 3;
    const auto entry = detail::iq2s_grid[(top << 8) | w.qs[group]];
    const int magnitude = static_cast<int>((entry >> (8 * (k % 8))) & 255);
    const auto scale = (w.scales[k / 32] >> ((k & 16) ? 4 : 0)) & 15;
    const bool negative = (w.qs[32 + group] >> (k % 8)) & 1;
    return half(w.d) * (scale + 0.5) / 4 * (negative ? -magnitude : magnitude);
}

inline double weight(const iq3_xxs& w, unsigned k) {
    const auto entry = detail::iq3xxs_grid[w.qs[k / 4]];
    const int magnitude = static_cast<int>((entry >> (8 * (k % 4))) & 255);
    const auto* header = w.qs + 64 + 4 * (k / 32);
    const unsigned first = 7 * ((k / 8) % 4);
    bool negative = false;
    for (unsigned j = 0; j < 7; ++j) {
        if (j == k % 8 || k % 8 == 7) {
            const unsigned bit = first + j;
            negative ^= (header[bit / 8] >> (bit % 8)) & 1;
        }
    }
    return half(w.d) * ((header[3] >> 4) + 0.5) / 2 * (negative ? -magnitude : magnitude);
}

struct result {
    double dot = 0;
    double l1 = 0;
};

template<class W>
result reference(const W* w, const q8_k* x, std::size_t blocks, const float* original = nullptr) {
    result sum;
    for (std::size_t b = 0; b < blocks; ++b) {
        for (unsigned k = 0; k < block_size; ++k) {
            const double a = original ? original[b * block_size + k]
                                      : static_cast<double>(x[b].d) * x[b].qs[k];
            const double term = weight(w[b], k) * a;
            sum.dot += term;
            sum.l1 += std::abs(term);
        }
    }
    return sum;
}

struct generator {
    std::mt19937 rng{0xc0205u};

    template<class W>
    void fill(W& w) {
        w.d = static_cast<std::uint16_t>(0x1400u + rng() % 0x1000u + (rng() & 0x8000u));
        for (auto& v : w.qs) v = static_cast<std::uint8_t>(rng());
        if constexpr (std::is_same_v<W, iq2_s>) {
            for (auto& v : w.qh) v = static_cast<std::uint8_t>(rng());
            for (auto& v : w.scales) v = static_cast<std::uint8_t>(rng());
        }
    }

    void fill(q8_k& a) {
        a = {};
        a.d = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 32768;
        for (unsigned k = 0; k < block_size; ++k) {
            a.qs[k] = static_cast<std::int8_t>(static_cast<int>(rng() % 256) - 128);
            a.bsums[k / 16] += a.qs[k];
        }
    }

    // Generate a float activation and a corresponding pre-quantized Q8_K block.
    void quantize(q8_k& a, float* original) {
        a = {};
        float peak = 0;
        for (unsigned k = 0; k < block_size; ++k) {
            const auto v = static_cast<float>(static_cast<int>(rng() % 65537) - 32768) / 32768;
            original[k] = v;
            if (std::abs(v) > std::abs(peak)) peak = v;
        }
        if (peak == 0) return;
        a.d = peak / -127;
        for (unsigned k = 0; k < block_size; ++k) {
            a.qs[k] = static_cast<std::int8_t>(std::round(original[k] / a.d));
            a.bsums[k / 16] += a.qs[k];
        }
    }
};

} // namespace oracle
