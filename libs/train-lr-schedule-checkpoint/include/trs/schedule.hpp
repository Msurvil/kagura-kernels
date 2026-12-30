#pragma once

#include <cstdint>

namespace trs {

enum class Schedule : std::uint8_t { Cosine, WSD, Linear, ConstantWithWarmup, InverseSqrt };
enum class Tail : std::uint8_t { Exponential, Sqrt, Cosine };

struct ScheduleConfig {
    Schedule kind = Schedule::Cosine;
    std::uint64_t warmup_steps = 0;
    std::uint64_t total_steps = 1;
    double lr_max = 1e-3;
    double lr_min = 0;
    double stable_fraction = 0.8;
    Tail tail = Tail::Cosine;
    double exponential_rate = 5.0;
    bool operator==(const ScheduleConfig&) const = default;
};

struct LrState {
    ScheduleConfig config{};
    std::uint64_t step = 0; // Step whose rate will be returned by next().
    bool operator==(const LrState&) const = default;
};

bool valid(const ScheduleConfig& config) noexcept;
double lr_at(const ScheduleConfig& config, std::uint64_t step);

class LearningRate {
public:
    explicit LearningRate(ScheduleConfig config);
    static LearningRate restore(const LrState& state);
    double current() const noexcept;
    double next() noexcept;
    const LrState& state() const noexcept { return state_; }

private:
    LrState state_;
    std::uint64_t decay_start_;
};

} // namespace trs
