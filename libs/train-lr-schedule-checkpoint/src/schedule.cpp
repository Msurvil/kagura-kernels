#include "trs/schedule.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace trs {
namespace {

std::uint64_t decay_start(const ScheduleConfig& c) {
    if (!valid(c)) {
        throw std::invalid_argument("invalid learning-rate configuration");
    }
    if (c.kind != Schedule::WSD) {
        return c.warmup_steps;
    }
    const auto remaining = c.total_steps - c.warmup_steps;
    const double span = static_cast<double>(remaining);
    const double stable = span * c.stable_fraction;
    // Reserve a decay step, and avoid converting a rounded 2^64 to uint64_t.
    return stable >= span ? c.total_steps - 1
                          : c.warmup_steps + static_cast<std::uint64_t>(stable);
}

double cosine(double t, double remaining) noexcept {
    // Evaluate the smaller half-angle near either endpoint.
    const double s = std::sin((std::numbers::pi / 2) * std::min(t, remaining));
    return t < remaining ? 1 - s * s : s * s;
}

double weight(const ScheduleConfig& c, std::uint64_t step, std::uint64_t start) noexcept {
    const double length = static_cast<double>(c.total_steps - start);
    const double t = static_cast<double>(step - start) / length;
    const double remaining = static_cast<double>(c.total_steps - step) / length;
    switch (c.kind) {
    case Schedule::Cosine:
        return cosine(t, remaining);
    case Schedule::Linear:
        return remaining;
    case Schedule::ConstantWithWarmup:
        return 1;
    case Schedule::InverseSqrt: {
        // Normalize 1/sqrt(scale + elapsed) to [1,0]. Rationalizing the
        // differences keeps a short decay after a very long warmup accurate.
        const double scale = static_cast<double>(std::max<std::uint64_t>(1, start));
        const double a = std::sqrt(scale);
        const double b = std::sqrt(scale + length);
        const double x = std::sqrt(scale + static_cast<double>(step - start));
        return (a / x) * remaining * ((b + a) / (b + x));
    }
    case Schedule::WSD:
        switch (c.tail) {
        case Tail::Cosine:
            return cosine(t, remaining);
        case Tail::Sqrt:
            return remaining / (1 + std::sqrt(t)); // 1 - sqrt(t)
        case Tail::Exponential: {
            const double rate = c.exponential_rate;
            if (rate < std::numeric_limits<double>::epsilon()) {
                return remaining;
            }
            return std::exp(-rate * t) * std::expm1(-rate * remaining) / std::expm1(-rate);
        }
        }
    }
    return 0;
}

double evaluate(const ScheduleConfig& c, std::uint64_t step, std::uint64_t start) noexcept {
    if (step >= c.total_steps) {
        return c.lr_min;
    }
    if (step < c.warmup_steps) {
        return c.lr_max * (static_cast<double>(step) / static_cast<double>(c.warmup_steps));
    }
    if (step <= start || c.kind == Schedule::ConstantWithWarmup) {
        return c.lr_max;
    }
    return std::lerp(c.lr_min, c.lr_max, std::clamp(weight(c, step, start), 0.0, 1.0));
}

} // namespace

bool valid(const ScheduleConfig& c) noexcept {
    return c.kind <= Schedule::InverseSqrt && c.tail <= Tail::Cosine &&
           c.warmup_steps < c.total_steps && std::isfinite(c.lr_max) &&
           c.lr_min >= 0 && c.lr_min <= c.lr_max &&
           c.stable_fraction >= 0 && c.stable_fraction <= 1 &&
           c.exponential_rate > 0 && std::isfinite(c.exponential_rate);
}

double lr_at(const ScheduleConfig& config, std::uint64_t step) {
    return evaluate(config, step, decay_start(config));
}

LearningRate::LearningRate(ScheduleConfig config)
    : state_{config, 0}, decay_start_(decay_start(config)) {}

LearningRate LearningRate::restore(const LrState& state) {
    LearningRate lr(state.config);
    lr.state_.step = state.step;
    return lr;
}

double LearningRate::current() const noexcept {
    return evaluate(state_.config, state_.step, decay_start_);
}

double LearningRate::next() noexcept {
    const double value = current();
    if (state_.step != std::numeric_limits<std::uint64_t>::max()) {
        ++state_.step;
    }
    return value;
}

} // namespace trs
