// SPDX-License-Identifier: MIT
#include <rope/rope.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace rope {
namespace {

bool positive(double value) noexcept {
    return value > 0.0 && std::isfinite(value);
}

void check_factors(std::span<const float> factors, std::size_t pairs) {
    if (factors.size() != pairs || !std::all_of(factors.begin(), factors.end(), positive)) {
        throw std::invalid_argument("LongRoPE needs a finite positive factor per pair");
    }
}

} // namespace

Frequencies build_frequencies(const Config& config, std::size_t context_length) {
    const auto pairs = config.rotary_dim / 2;
    if (pairs == 0 || config.rotary_dim % 2 != 0 || context_length == 0 ||
        !std::isfinite(config.base) || config.base <= 1.0) {
        throw std::invalid_argument("expected positive even rotary_dim, nonempty context and base > 1");
    }
    const double scale = config.scale;
    const double count = static_cast<double>(pairs);
    double low = 0.0, ramp_width = 1.0;
    std::span<const float> factors;
    Frequencies result;

    switch (config.variant) {
    case Variant::Standard:
        break;
    case Variant::LinearScale:
        if (!positive(scale)) {
            throw std::invalid_argument("linear scale must be finite and positive");
        }
        break;
    case Variant::NtkAware:
        if (pairs < 2 || !positive(scale)) {
            throw std::invalid_argument("NTK needs rotary_dim > 2 and finite positive scale");
        }
        break;
    case Variant::YaRN: {
        if (!positive(scale) || scale < 1.0 || config.original_context == 0 ||
            !positive(config.beta_fast) || !positive(config.beta_slow) ||
            config.beta_fast <= config.beta_slow) {
            throw std::invalid_argument("YaRN needs scale >= 1, original_context > 0 and fast > slow > 0");
        }
        // Solve for the pair making beta revolutions over the original context.
        const double cycles = static_cast<double>(config.original_context) / (2 * std::numbers::pi);
        const auto boundary = [&](double beta) {
            return count * (std::log(cycles) - std::log(beta)) / std::log(config.base);
        };
        low = std::floor(boundary(config.beta_fast));
        ramp_width = std::max(1.0, std::ceil(boundary(config.beta_slow)) - low);
        result.mscale = 1.0 + 0.1 * std::log(scale);
        break;
    }
    case Variant::LongRoPE:
        if (config.original_context == 0) {
            throw std::invalid_argument("LongRoPE needs a positive original_context");
        }
        check_factors(config.short_factor, pairs);
        check_factors(config.long_factor, pairs);
        factors = context_length > config.original_context ? config.long_factor : config.short_factor;
        break;
    default:
        throw std::invalid_argument("unknown RoPE variant");
    }

    result.inv_freq.resize(pairs);
    for (std::size_t i = 0; i < pairs; ++i) {
        const double index = static_cast<double>(i);
        double frequency = std::pow(config.base, -index / count);
        switch (config.variant) {
        case Variant::Standard:
            break;
        case Variant::LinearScale:
            frequency /= scale;
            break;
        case Variant::NtkAware:
            // Equivalent to changing base by scale^(dim/(dim-2)), without a large intermediate.
            frequency *= std::pow(scale, -index / (count - 1.0));
            break;
        case Variant::YaRN: {
            const double ramp = std::clamp((index - low) / ramp_width, 0.0, 1.0);
            frequency *= (1.0 - ramp) + ramp / scale;
            break;
        }
        case Variant::LongRoPE:
            frequency /= factors[i];
            break;
        }
        if (!positive(frequency)) {
            throw std::invalid_argument("frequency outside representable range");
        }
        result.inv_freq[i] = frequency;
    }
    return result;
}

Table::Table(const Config& config, std::size_t positions, Amplitude amplitude)
    : Table(build_frequencies(config, positions), positions, amplitude) {}

Table::Table(const Frequencies& frequencies, std::size_t positions, Amplitude amplitude)
    : pairs_(frequencies.inv_freq.size()), mscale_(frequencies.mscale) {
    if (pairs_ == 0 || positions == 0 || !positive(mscale_) ||
        mscale_ > std::numeric_limits<float>::max() ||
        (amplitude != Amplitude::Unit && amplitude != Amplitude::ApplyMscale)) {
        throw std::invalid_argument("invalid table dimensions or amplitude");
    }
    if (positions > values_.max_size() / pairs_ / 2) {
        throw std::length_error("RoPE table too large");
    }
    const double last = static_cast<double>(positions - 1);
    for (const double freq : frequencies.inv_freq) {
        if (!positive(freq) || !std::isfinite(freq * last)) {
            throw std::invalid_argument("invalid RoPE frequency or phase");
        }
    }
    const double gain = amplitude == Amplitude::ApplyMscale ? mscale_ : 1.0;
    values_.resize(positions * rotary_dim());
    for (std::size_t p = 0; p < positions; ++p) {
        float* const cos = values_.data() + p * rotary_dim();
        float* const sin = cos + pairs_;
        for (std::size_t i = 0; i < pairs_; ++i) {
            const double angle = static_cast<double>(p) * frequencies.inv_freq[i];
            cos[i] = static_cast<float>(gain * std::cos(angle));
            sin[i] = static_cast<float>(gain * std::sin(angle));
        }
    }
}

Table::Row Table::row(std::size_t position) const {
    if (position >= positions()) {
        throw std::out_of_range("RoPE position outside table");
    }
    const float* const start = values_.data() + position * rotary_dim();
    return {{start, pairs_}, {start + pairs_, pairs_}};
}

static_assert(sizeof(fp16) == 2 && sizeof(bf16) == 2);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

fp16::fp16(float value) noexcept {
    const auto word = std::bit_cast<std::uint32_t>(value);
    const auto sign = (word >> 16) & 0x8000u;
    const auto exponent = (word >> 23) & 255u;
    const auto fraction = word & 0x7fffffu;
    std::uint32_t magnitude = 0;
    if (exponent >= 143) {
        magnitude = 0x7c00u;
        if (exponent == 255 && fraction != 0) {
            magnitude |= 0x200u | (fraction >> 13);
        }
    } else if (exponent >= 113) {
        const auto rounded = fraction + 0xfffu + ((fraction >> 13) & 1u);
        magnitude = ((exponent - 112) << 10) + (rounded >> 13);
    } else if (exponent >= 102) {
        // Include the hidden bit when shifting into the subnormal range.
        const auto shift = 126u - exponent;
        const auto mantissa = fraction | 0x800000u;
        const auto halfway = 1u << (shift - 1u);
        magnitude = (mantissa + halfway - 1u + ((mantissa >> shift) & 1u)) >> shift;
    }
    bits = static_cast<std::uint16_t>(sign | magnitude);
}

fp16::operator float() const noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto exponent = (bits >> 10) & 31u;
    const auto fraction = bits & 0x3ffu;
    if (exponent == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -magnitude : magnitude;
    }
    const auto bias = exponent == 31 ? 255u : exponent + 112u;
    const auto quiet = exponent == 31 && fraction != 0 ? 0x400000u : 0u;
    return std::bit_cast<float>(sign | (bias << 23) | (fraction << 13) | quiet);
}

bf16::bf16(float value) noexcept {
    const auto word = std::bit_cast<std::uint32_t>(value);
    if ((word & 0x7fffffffu) > 0x7f800000u) {
        bits = static_cast<std::uint16_t>((word >> 16) | 0x40u);
    } else {
        bits = static_cast<std::uint16_t>((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
    }
}

bf16::operator float() const noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

} // namespace rope
