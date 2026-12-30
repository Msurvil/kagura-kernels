#include "graph_quant_observer/observer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace graph_quant_observer {
namespace {

constexpr float kEpsilon = 1.0e-12F;

ObserverConfig normalize_config(ObserverConfig config) noexcept {
    if (config.quant_min >= config.quant_max) {
        config.quant_min = -127;
        config.quant_max = 127;
    }
    if (!(config.percentile > 0.5F && config.percentile <= 1.0F)) {
        config.percentile = 0.999F;
    }
    if (config.reservoir_capacity == 0) {
        config.reservoir_capacity = 1;
    }
    if (config.mse_candidates == 0) {
        config.mse_candidates = 1;
    }
    if (config.seed == 0) {
        config.seed = 0x9e3779b9U;
    }
    return config;
}

float absolute(float value) noexcept {
    return std::fabs(value);
}

int rounded_int(float value) noexcept {
    return value >= 0.0F ? static_cast<int>(std::floor(value + 0.5F))
                        : static_cast<int>(std::ceil(value - 0.5F));
}

int clamp_int(int value, int low, int high) noexcept {
    return value < low ? low : (value > high ? high : value);
}

QuantizationParams make_params(float low, float high, const ObserverConfig& config,
                               std::uint64_t sample_count, float mse) noexcept {
    QuantizationParams result;
    result.min_value = low;
    result.max_value = high;
    result.sample_count = sample_count;
    result.mse = mse;
    if (!std::isfinite(low) || !std::isfinite(high) || low > high || sample_count == 0) {
        return result;
    }

    if (config.mode == QuantizationMode::Symmetric) {
        const float peak = std::max(absolute(low), absolute(high));
        const int magnitude = std::max(absolute(static_cast<float>(config.quant_min)) >
                                           absolute(static_cast<float>(config.quant_max))
                                           ? -config.quant_min
                                           : config.quant_max,
                                       1);
        result.scale = peak > kEpsilon ? peak / static_cast<float>(magnitude) : 1.0F;
        result.zero_point = 0;
        result.min_value = -result.scale * static_cast<float>(magnitude);
        result.max_value = result.scale * static_cast<float>(magnitude);
    } else {
        const float denominator = static_cast<float>(config.quant_max - config.quant_min);
        const float range = high - low;
        if (range <= kEpsilon || denominator <= 0.0F) {
            result.scale = 1.0F;
            result.zero_point = clamp_int(config.quant_min, config.quant_min, config.quant_max);
        } else {
            result.scale = range / denominator;
            const float zero = static_cast<float>(config.quant_min) - low / result.scale;
            result.zero_point = clamp_int(rounded_int(zero), config.quant_min, config.quant_max);
        }
    }
    result.valid = std::isfinite(result.scale) && result.scale > 0.0F;
    return result;
}

class MinMaxObserver final : public Observer {
public:
    explicit MinMaxObserver(ObserverConfig config) : config_(normalize_config(config)) { reset(); }

    void reset() noexcept override {
        low_ = std::numeric_limits<float>::infinity();
        high_ = -std::numeric_limits<float>::infinity();
        count_ = 0;
    }

    void observe(std::span<const float> values) noexcept override {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                continue;
            }
            low_ = std::min(low_, value);
            high_ = std::max(high_, value);
            ++count_;
        }
    }

    [[nodiscard]] QuantizationParams finalize() override {
        return make_params(low_, high_, config_, count_, 0.0F);
    }

    [[nodiscard]] std::uint64_t sample_count() const noexcept override { return count_; }
    [[nodiscard]] float observed_min() const noexcept override { return low_; }
    [[nodiscard]] float observed_max() const noexcept override { return high_; }

private:
    ObserverConfig config_;
    float low_{0.0F};
    float high_{0.0F};
    std::uint64_t count_{0};
};

class Reservoir {
public:
    Reservoir(std::size_t capacity, std::uint32_t seed)
        : values_(capacity, 0.0F), seed_(seed == 0 ? 0x9e3779b9U : seed) {}

    void reset() noexcept {
        count_ = 0;
        stored_ = 0;
        state_ = seed_;
    }

    void add(float value) noexcept {
        if (!std::isfinite(value)) {
            return;
        }
        ++count_;
        if (stored_ < values_.size()) {
            values_[stored_++] = value;
            return;
        }
        const std::uint32_t random = next_random();
        const std::uint64_t slot = static_cast<std::uint64_t>(random) % count_;
        if (slot < values_.size()) {
            values_[static_cast<std::size_t>(slot)] = value;
        }
    }

    [[nodiscard]] const std::vector<float>& values() const noexcept { return values_; }
    [[nodiscard]] std::size_t stored() const noexcept { return stored_; }
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }

private:
    std::uint32_t next_random() noexcept {
        std::uint32_t value = state_;
        value ^= value << 13U;
        value ^= value >> 17U;
        value ^= value << 5U;
        state_ = value;
        return value;
    }

    std::vector<float> values_;
    std::uint32_t seed_;
    std::uint32_t state_{0};
    std::uint64_t count_{0};
    std::size_t stored_{0};
};

float quantile(std::vector<float>& sorted, std::size_t count, float probability) noexcept {
    if (count == 0) {
        return 0.0F;
    }
    const float position = probability * static_cast<float>(count - 1);
    const std::size_t lower = static_cast<std::size_t>(position);
    const std::size_t upper = std::min(lower + 1, count - 1);
    const float fraction = position - static_cast<float>(lower);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * fraction;
}

class PercentileObserver final : public Observer {
public:
    explicit PercentileObserver(ObserverConfig config)
        : config_(normalize_config(config)), reservoir_(config_.reservoir_capacity, config_.seed),
          scratch_(config_.reservoir_capacity, 0.0F) {
        reset();
    }

    void reset() noexcept override {
        reservoir_.reset();
        low_ = std::numeric_limits<float>::infinity();
        high_ = -std::numeric_limits<float>::infinity();
    }

    void observe(std::span<const float> values) noexcept override {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                continue;
            }
            low_ = std::min(low_, value);
            high_ = std::max(high_, value);
            reservoir_.add(value);
        }
    }

    [[nodiscard]] QuantizationParams finalize() override {
        if (reservoir_.stored() == 0) {
            return {};
        }
        const auto& values = reservoir_.values();
        const std::size_t count = reservoir_.stored();
        if (config_.mode == QuantizationMode::Symmetric) {
            for (std::size_t index = 0; index < count; ++index) {
                scratch_[index] = absolute(values[index]);
            }
            std::sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(count));
            const float peak = quantile(scratch_, count, config_.percentile);
            return make_params(-peak, peak, config_, reservoir_.count(), 0.0F);
        }
        for (std::size_t index = 0; index < count; ++index) {
            scratch_[index] = values[index];
        }
        std::sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(count));
        const float tail = (1.0F - config_.percentile) * 0.5F;
        const float clipped_low = quantile(scratch_, count, tail);
        const float clipped_high = quantile(scratch_, count, 1.0F - tail);
        return make_params(clipped_low, clipped_high, config_, reservoir_.count(), 0.0F);
    }

    [[nodiscard]] std::uint64_t sample_count() const noexcept override { return reservoir_.count(); }
    [[nodiscard]] float observed_min() const noexcept override { return low_; }
    [[nodiscard]] float observed_max() const noexcept override { return high_; }

private:
    ObserverConfig config_;
    Reservoir reservoir_;
    std::vector<float> scratch_;
    float low_{0.0F};
    float high_{0.0F};
};

class MseObserver final : public Observer {
public:
    explicit MseObserver(ObserverConfig config)
        : config_(normalize_config(config)), reservoir_(config_.reservoir_capacity, config_.seed) {
        reset();
    }

    void reset() noexcept override {
        reservoir_.reset();
        low_ = std::numeric_limits<float>::infinity();
        high_ = -std::numeric_limits<float>::infinity();
    }

    void observe(std::span<const float> values) noexcept override {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                continue;
            }
            low_ = std::min(low_, value);
            high_ = std::max(high_, value);
            reservoir_.add(value);
        }
    }

    [[nodiscard]] QuantizationParams finalize() override {
        if (reservoir_.stored() == 0) {
            return {};
        }
        float peak = std::max(absolute(low_), absolute(high_));
        if (peak <= kEpsilon) {
            if (config_.mode == QuantizationMode::Asymmetric) {
                return make_params(low_, high_, config_, reservoir_.count(), 0.0F);
            }
            return make_params(-peak, peak, config_, reservoir_.count(), 0.0F);
        }
        const std::size_t candidates = config_.mse_candidates;
        const auto& values = reservoir_.values();
        float best_peak = peak;
        float best_low = low_;
        float best_high = high_;
        float best_error = std::numeric_limits<float>::infinity();
        for (std::size_t candidate = 0; candidate < candidates; ++candidate) {
            const float fraction = 0.25F + 0.75F *
                (static_cast<float>(candidate + 1) / static_cast<float>(candidates));
            const float threshold = peak * fraction;
            float candidate_low = -threshold;
            float candidate_high = threshold;
            if (config_.mode == QuantizationMode::Asymmetric) {
                const float range = high_ - low_;
                const float trim = range * (1.0F - fraction) * 0.5F;
                candidate_low = low_ + trim;
                candidate_high = high_ - trim;
            }
            const QuantizationParams candidate_params =
                make_params(candidate_low, candidate_high, config_, reservoir_.count(), 0.0F);
            const float scale = candidate_params.scale;
            float error = 0.0F;
            for (std::size_t index = 0; index < reservoir_.stored(); ++index) {
                const float clamped = std::max(candidate_low,
                                               std::min(candidate_high, values[index]));
                const float shifted = clamped / scale +
                                      static_cast<float>(candidate_params.zero_point);
                const float quantized = static_cast<float>(
                    rounded_int(shifted));
                const float reconstructed =
                    (quantized - static_cast<float>(candidate_params.zero_point)) * scale;
                const float difference = values[index] - reconstructed;
                error += difference * difference;
            }
            error /= static_cast<float>(reservoir_.stored());
            if (error < best_error) {
                best_error = error;
                best_peak = threshold;
                best_low = candidate_low;
                best_high = candidate_high;
            }
        }
        if (config_.mode == QuantizationMode::Symmetric) {
            best_low = -best_peak;
            best_high = best_peak;
        }
        return make_params(best_low, best_high, config_, reservoir_.count(), best_error);
    }

    [[nodiscard]] std::uint64_t sample_count() const noexcept override { return reservoir_.count(); }
    [[nodiscard]] float observed_min() const noexcept override { return low_; }
    [[nodiscard]] float observed_max() const noexcept override { return high_; }

private:
    ObserverConfig config_;
    Reservoir reservoir_;
    float low_{0.0F};
    float high_{0.0F};
};

}  // namespace

std::unique_ptr<Observer> make_observer(const ObserverConfig& config) {
    switch (config.kind) {
    case ObserverKind::Percentile:
        return std::make_unique<PercentileObserver>(config);
    case ObserverKind::Mse:
        return std::make_unique<MseObserver>(config);
    case ObserverKind::MinMax:
    default:
        return std::make_unique<MinMaxObserver>(config);
    }
}

}  // namespace graph_quant_observer
