#include <rope/rope.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numbers>
#include <stdexcept>

namespace rope {
namespace {

constexpr std::size_t alignment = 64;
constexpr std::size_t line = alignment / sizeof(float);
constexpr double tau = 2.0 * std::numbers::pi;

void validate(const Config& c) {
    if (!c.head_dim || c.head_dim % 2 != 0 || !c.orig_ctx || !c.target_ctx) {
        throw std::invalid_argument("expected positive contexts and a positive even head dimension");
    }
    if (!std::isfinite(c.base_theta) || c.base_theta <= 1.0) {
        throw std::invalid_argument("base_theta must be finite and greater than one");
    }
    switch (c.scaling) {
    case Scaling::base:
    case Scaling::linear:
    case Scaling::ntk_aware:
        break;
    case Scaling::ntk_by_parts:
    case Scaling::yarn:
        if (!std::isfinite(c.beta_fast) || !(c.beta_fast > c.beta_slow && c.beta_slow > 0.0)) {
            throw std::invalid_argument("expected finite beta_fast > beta_slow > 0");
        }
        break;
    default:
        throw std::invalid_argument("invalid scaling mode");
    }
}

void generate(const Config& c, double scale, std::span<double> frequencies) {
    const auto d = static_cast<double>(c.head_dim);
    const auto length = static_cast<double>(c.orig_ctx);
    // Invert the number of rotations per original context to a pair index.
    const auto corr_dim = [&](double rotations) {
        return d * std::log(length / (tau * rotations)) / (2.0 * std::log(c.base_theta));
    };
    double low = 0.0;
    double high = 0.0;
    if (c.scaling == Scaling::yarn) {
        low = std::max(0.0, std::floor(corr_dim(c.beta_fast)));
        high = std::min(d - 1.0, std::ceil(corr_dim(c.beta_slow)));
    }

    for (std::size_t i = 0; i < frequencies.size(); ++i) {
        const auto index = static_cast<double>(i);
        const double base = std::pow(c.base_theta, -2.0 * index / d);
        const double linear = base / scale;
        double frequency = base;
        switch (c.scaling) {
        case Scaling::base:
            break;
        case Scaling::linear:
            frequency = linear;
            break;
        case Scaling::ntk_aware:
            // Equivalent to multiplying theta by scale^(d/(d-2)).
            // Pair zero is unchanged, even for a two-component head.
            if (i != 0) {
                frequency *= std::pow(scale, -2.0 * index / (d - 2.0));
            }
            break;
        case Scaling::ntk_by_parts: {
            const double rotations = length * base / tau;
            const double keep = std::clamp((rotations - c.beta_slow) /
                                           (c.beta_fast - c.beta_slow), 0.0, 1.0);
            frequency = std::lerp(linear, base, keep);
            break;
        }
        case Scaling::yarn: {
            // Short wavelengths retain the base frequency. At long wavelengths
            // use linear interpolation of positions, with a ramp in pair index.
            const double weight = high < 0.0 ? 1.0 :
                                  index <= low ? 0.0 :
                                  index >= high ? 1.0 : (index - low) / (high - low);
            frequency = std::lerp(base, linear, weight);
            break;
        }
        }
        frequencies[i] = frequency;
    }
}

} // namespace

void Cache::Deleter::operator()(float* ptr) const noexcept {
    ::operator delete[](ptr, std::align_val_t{alignment});
}

Cache::Cache(Config config) : config_(config) {
    validate(config);
    const auto pairs = config.head_dim / 2;
    stride_ = ((pairs + line - 1) / line) * line;
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (stride_ > max_bytes / (2 * sizeof(float)) / config.target_ctx) {
        throw std::length_error("RoPE table too large");
    }
    scale_ = std::max(1.0, static_cast<double>(config.target_ctx) /
                           static_cast<double>(config.orig_ctx));
    mscale_ = config.scaling == Scaling::yarn ? 1.0 + 0.1 * std::log(scale_) : 1.0;
    frequencies_.resize(pairs);
    generate(config, scale_, frequencies_);

    table_.reset(static_cast<float*>(::operator new[](table_bytes(), std::align_val_t{alignment})));
    const double gain = amplitude();
    for (std::size_t p = 0; p < config.target_ctx; ++p) {
        float* const cosines = table_.get() + 2 * stride_ * p;
        float* const sines = cosines + stride_;
        for (std::size_t i = 0; i < pairs; ++i) {
            const double phase = static_cast<double>(p) * frequencies_[i];
            cosines[i] = static_cast<float>(gain * std::cos(phase));
            sines[i] = static_cast<float>(gain * std::sin(phase));
        }
    }
}

Row Cache::row(std::size_t position) const {
    if (position >= config_.target_ctx) {
        throw std::out_of_range("RoPE position exceeds cache");
    }
    const float* const start = table_.get() + 2 * stride_ * position;
    return {{start, frequencies_.size()}, {start + stride_, frequencies_.size()}};
}

} // namespace rope
