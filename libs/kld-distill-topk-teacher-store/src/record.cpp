// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace kld {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

std::uint16_t to_fp16(float value) noexcept {
    const auto word = std::bit_cast<std::uint32_t>(value);
    const auto sign = (word >> 16) & 0x8000u;
    const auto exponent = (word >> 23) & 255u;
    const auto mantissa = word & 0x7fffffu;
    if (exponent >= 143) {
        const auto code = exponent == 255 && mantissa ? 0x7e00u : 0x7c00u;
        return static_cast<std::uint16_t>(sign | code);
    }
    if (exponent < 102) return static_cast<std::uint16_t>(sign);

    // Subnormals include the implicit leading bit in the shifted significand.
    const bool tiny = exponent < 113;
    const auto shift = tiny ? 126u - exponent : 13u;
    const auto significand = tiny ? 0x800000u | mantissa : mantissa;
    auto half = tiny ? 0u : (exponent - 112u) << 10;
    half += significand >> shift;
    const auto midpoint = 1u << (shift - 1);
    const auto remainder = significand & ((midpoint << 1) - 1);
    if (remainder > midpoint || (remainder == midpoint && (half & 1u))) ++half;
    return static_cast<std::uint16_t>(sign | half);
}

float from_fp16(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    auto exponent = static_cast<std::uint32_t>((bits >> 10) & 31u);
    auto mantissa = static_cast<std::uint32_t>(bits & 1023u);
    if (exponent == 0) {
        if (mantissa == 0) return std::bit_cast<float>(sign);
        exponent = 113;
        while ((mantissa & 1024u) == 0) {
            mantissa <<= 1;
            --exponent;
        }
        mantissa &= 1023u;
    } else {
        exponent = exponent == 31 ? 255 : exponent + 112;
    }
    return std::bit_cast<float>(sign | (exponent << 23) | (mantissa << 13));
}

namespace {
struct Decoded {
    Distribution weight{};
    double mass = 0;
    float tail = 0;
};

Decoded decode(const std::array<Entry, top_k>& top, float lse, std::uint32_t vocab,
               const detail::Kernels& kernel) {
    if (vocab < top_k || !std::isfinite(lse))
        throw std::invalid_argument("invalid vocabulary or normalizer");

    std::array<std::uint32_t, 2 * top_k> seen;
    seen.fill(UINT32_MAX);
    Decoded result;
    std::array<float, top_k> logits;
    double largest = -65504, smallest = 65504;
    unsigned max_exponent = 1;
    for (std::size_t i = 0; i < top_k; ++i) {
        const auto [id, bits] = top[i];
        const double x = from_fp16(bits);
        if (id >= vocab || !std::isfinite(x))
            throw std::invalid_argument("invalid teacher id or FP16 logit");
        std::size_t slot = id % seen.size();
        while (seen[slot] != UINT32_MAX) {
            if (seen[slot] == id) throw std::invalid_argument("duplicate teacher id");
            slot = (slot + 1) % seen.size();
        }
        seen[slot] = id;
        largest = std::max(largest, x);
        smallest = std::min(smallest, x);
        max_exponent = std::max(max_exponent, (bits >> 10) & 31u);
        logits[i] = static_cast<float>(x);
    }

    // Bound the change in logsumexp by the largest rounding error of a
    // retained logit plus the FP32 rounding of the source normalizer.
    if (lse < -65520 || lse > 65543) throw std::invalid_argument("invalid logsumexp");
    const double lse_error =
        (std::nextafter(std::abs(lse), std::numeric_limits<float>::infinity()) - std::abs(lse)) * 0.5;
    const double error = std::ldexp(1.0, static_cast<int>(max_exponent) - 26)
        + lse_error;
    if (lse < largest - error) throw std::invalid_argument("logsumexp below maximum");
    // Use identical exponentials and record-order summation on all platforms.
    // One ulp can change the FP32 residual when mass is close to one.
    kernel.weights(logits.data(), result.weight.data(), top_k, lse, 1.0);
    result.mass = std::accumulate(result.weight.begin(), result.weight.end(), 0.0);
    const double upper = result.mass + (vocab - top_k) * std::exp(smallest - lse);
    if (result.mass > std::exp(error) + 1e-12 || upper < std::exp(-error) - 1e-12)
        throw std::invalid_argument("inconsistent top logits and logsumexp");
    if (result.mass > 1 || upper < 1) {
        // A large negative outlier can have a coarse FP16 spacing. Do not
        // let its rounding budget hide a malformed high-probability entry.
        double lower = 0, higher = 0;
        for (std::size_t i = 0; i < top_k; ++i) {
            const int e = std::max(1, (top[i].fp16_logit >> 10) & 31);
            const double factor = std::exp(std::ldexp(1.0, e - 26) + lse_error);
            lower += result.weight[i] / factor;
            higher += result.weight[i] * factor;
        }
        higher += (vocab - top_k) * std::exp(smallest - lse + error);
        if (lower > 1 + 1e-12 || higher < 1 - 1e-12)
            throw std::invalid_argument("logsumexp outside FP16 rounding bounds");
    }

    if (vocab > top_k)
        result.tail = static_cast<float>(std::max(0.0, 1.0 - result.mass));
    return result;
}

Decoded checked(const Record& teacher, std::uint32_t vocab, const detail::Kernels& kernel) {
    auto decoded = decode(teacher.top, teacher.full_logsumexp, vocab, kernel);
    if (teacher.tail_prob != decoded.tail)
        throw std::invalid_argument("tail probability does not match stored logits");
    return decoded;
}

// Close the last few ulps without changing the stored tail. If the ordered
// sum absorbs the correction, multiples of 2^-53 sum exactly through one.
void conserve(Distribution& p) {
    const auto total = [&] { return std::accumulate(p.begin(), p.end(), 0.0); };
    const double delta = 1.0 - total();
    if (delta == 0) return;
    const auto largest = std::max_element(p.begin(), p.end() - 1);
    *largest += delta;
    if (*largest >= 0 && total() == 1.0) return;

    double remaining = 1.0 - p.back();
    for (auto it = p.begin(); it != p.end() - 1; ++it) {
        if (it == largest) continue;
        *it = std::min(remaining, std::nearbyint(*it * 0x1p53) * 0x1p-53);
        remaining -= *it;
    }
    *largest = remaining;
}
} // namespace

float residual(const std::array<Entry, top_k>& top, float full_logsumexp,
               std::uint32_t vocab) {
    return decode(top, full_logsumexp, vocab, detail::automatic()).tail;
}

void validate(const Record& record, std::uint32_t vocab) {
    (void)checked(record, vocab, detail::automatic());
}

Record make_record(std::span<const float> logits) {
    if (logits.size() < top_k || logits.size() > UINT32_MAX)
        throw std::invalid_argument("invalid teacher vocabulary");
    std::array<std::uint32_t, top_k> ids;
    std::iota(ids.begin(), ids.end(), 0u);
    const auto better = [logits](auto a, auto b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    for (float x : logits)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite teacher logit");
    std::make_heap(ids.begin(), ids.end(), better);
    for (std::size_t i = top_k; i < logits.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        if (better(id, ids.front())) {
            std::pop_heap(ids.begin(), ids.end(), better);
            ids.back() = id;
            std::push_heap(ids.begin(), ids.end(), better);
        }
    }
    std::sort_heap(ids.begin(), ids.end(), better);
    const double maximum = logits[ids.front()];
    double sum = 0;
    for (float x : logits) sum += std::exp(x - maximum);

    Record result{};
    for (std::size_t i = 0; i < top_k; ++i)
        result.top[i] = {ids[i], to_fp16(logits[ids[i]])};
    result.full_logsumexp = static_cast<float>(maximum + std::log(sum));
    result.tail_prob = residual(result.top, result.full_logsumexp,
                                static_cast<std::uint32_t>(logits.size()));
    return result;
}

void detail::check_temperature(double t) {
    if (!(t >= std::numeric_limits<float>::min() && t <= std::numeric_limits<float>::max()))
        throw std::invalid_argument("temperature must be in the positive normal FP32 range");
}

Distribution detail::target(const Record& teacher, std::uint32_t vocab,
                            double temperature, bool buckets, const Kernels& kernel) {
    auto d = checked(teacher, vocab, kernel);
    auto& p = d.weight;
    const double kept = 1.0 - d.tail;
    if (temperature == 1.0 || kept == 0) {
        // Preserve the exact stored tail. This also corrects a small excess
        // when rounding the top logits made their raw mass exceed one.
        for (std::size_t i = 0; i < top_k; ++i) p[i] *= kept / d.mass;
        p[top_k] = d.tail;
        conserve(p);
        return p;
    }

    // Reconstruct log probabilities before applying T, including logits
    // whose unscaled exponentials would have underflowed.
    const double multiplicity = buckets ? 1.0 : static_cast<double>(vocab - top_k);
    const double offset = std::log(kept / d.mass) - teacher.full_logsumexp;
    for (std::size_t i = 0; i < top_k; ++i)
        p[i] = from_fp16(teacher.top[i].fp16_logit) + offset;
    p[top_k] = d.tail > 0 ? std::log(d.tail / multiplicity)
                          : -std::numeric_limits<double>::infinity();
    const double maximum = *std::max_element(p.begin(), p.end());
    for (double& x : p) x = std::exp((x - maximum) / temperature);
    p[top_k] *= multiplicity;
    const double sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (double& x : p) x /= sum;
    conserve(p);
    return p;
}

Distribution probabilities(const Record& teacher, std::uint32_t vocab, double temperature) {
    detail::check_temperature(temperature);
    return detail::target(teacher, vocab, temperature, false, detail::automatic());
}

} // namespace kld
