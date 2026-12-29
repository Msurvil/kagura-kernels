#pragma once

#include "nvme/plan.hpp"

namespace nvme {

struct Measurement {
    double gb_per_s;
    double p99_us;
};

// Use next() to plan one batch, then feed back its measurement exactly once.
class AdaptiveQdController {
public:
    [[nodiscard]] Settings next() const noexcept { return next_; }
    [[nodiscard]] Settings best() const noexcept { return best_; }
    [[nodiscard]] bool settled() const noexcept { return phase_ == Phase::tracking; }
    [[nodiscard]] bool observe(Measurement sample) noexcept;
    void reset() noexcept { *this = {}; }

private:
    enum class Phase { initial, widths, depth, recheck, tracking };
    void schedule() noexcept;
    void track(Measurement sample) noexcept;
    void schedule_probe() noexcept;
    static double score(Measurement sample) noexcept;

    Settings next_{}, best_{}, center_{};
    Measurement estimate_{};
    Phase phase_ = Phase::initial;
    unsigned cursor_ = 0;
    unsigned step_ = 8;
    unsigned changes_ = 0;
    unsigned stable_batches_ = 0;
    unsigned probe_index_ = 0;
};

} // namespace nvme
