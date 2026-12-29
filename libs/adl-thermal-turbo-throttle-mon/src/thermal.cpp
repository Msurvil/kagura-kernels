// SPDX-License-Identifier: MIT
#include <adl/thermal.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace adl::thermal {
namespace {

constexpr std::uint32_t defaults[] = {12, 14, 16};

double smooth(double previous, double sample, double alpha) noexcept {
    // Both measurements are positive. Zero marks an unseeded average.
    if (previous == 0.0 || alpha == 1.0) {
        return sample;
    }
    return previous + alpha * (sample - previous);
}

bool sustained(double value, double reference, const Policy& policy,
               std::uint32_t& streak, bool& rising) noexcept {
    if (value == 0.0 || reference == 0.0 ||
        std::abs(value - reference) <= policy.change_fraction * reference) {
        streak = 0;
        return false;
    }
    const bool up = value > reference;
    streak = (up == rising) ? streak + 1 : 1;
    rising = up;
    return streak == policy.change_rounds;
}

} // namespace

bool Round::valid() const noexcept {
    return workers != 0 && bytes != 0 && elapsed_ns != 0 &&
           mhz >= 0.0 && std::isfinite(mhz);
}

double Round::gb_per_second() const noexcept {
    // Both SI factors are 10^9. Converting first also avoids integer overflow.
    return elapsed_ns ? static_cast<double>(bytes) / static_cast<double>(elapsed_ns) : 0.0;
}

double Metrics::frequency_drift() const noexcept {
    return peak_ewma_mhz == 0.0 ? 0.0 : (ewma_mhz - peak_ewma_mhz) / peak_ewma_mhz;
}

Monitor::Monitor(double alpha) : alpha_(alpha) {
    if (!(alpha > 0.0 && alpha <= 1.0)) {
        throw std::invalid_argument("alpha must be in (0, 1]");
    }
}

bool Monitor::observe(Round round) noexcept {
    auto& m = metrics_;
    if (!round.valid() || (m.workers != 0 && m.workers != round.workers)) {
        return false;
    }
    m.workers = round.workers;
    if (m.samples != (std::numeric_limits<std::uint64_t>::max)()) {
        ++m.samples;
    }
    m.gb_s = round.gb_per_second();
    m.ewma_gb_s = smooth(m.ewma_gb_s, m.gb_s, alpha_);
    m.mhz = round.mhz;
    if (round.mhz != 0.0) {
        m.ewma_mhz = smooth(m.ewma_mhz, round.mhz, alpha_);
        if (m.ewma_mhz > m.peak_ewma_mhz) {
            m.peak_ewma_mhz = m.ewma_mhz;
        }
    }
    return true;
}

Controller::Controller(Policy policy) : Controller(defaults, 16, policy) {}

Controller::Controller(std::span<const std::uint32_t> candidates,
                       std::uint32_t initial, Policy policy)
    : policy_(policy), size_(candidates.size()) {
    // A down move followed by the inverse ratio must never qualify as an up move.
    if (size_ == 0 || size_ > max_candidates || policy.measure_rounds == 0 ||
        !(policy.up_gain >= 0.0 && policy.up_gain <= 1.0 &&
          policy.down_loss >= 0.0 &&
          policy.down_loss <= policy.up_gain / (1.0 + policy.up_gain) &&
          policy.change_fraction > 0.0 && policy.change_fraction <= 1.0)) {
        throw std::invalid_argument("invalid candidate count or search policy");
    }
    const Monitor empty(policy.alpha);
    for (std::size_t i = 0; i < size_; ++i) {
        if (candidates[i] == 0 || (i && candidates[i] <= candidates[i - 1])) {
            throw std::invalid_argument("worker counts must be positive and increasing");
        }
        candidates_[i] = candidates[i];
        monitors_[i] = empty;
        if (candidates[i] == initial) {
            initial_ = i;
        }
    }
    if (candidates_[initial_] != initial) {
        throw std::invalid_argument("initial worker count must be a candidate");
    }
    reset();
}

void Controller::reset() noexcept {
    for (std::size_t i = 0; i < size_; ++i) {
        monitors_[i].reset();
    }
    best_ = initial_;
    tested_lower_ = tested_higher_ = false;
    begin_baseline(true);
}

const Metrics* Controller::metrics(std::uint32_t workers) const noexcept {
    for (std::size_t i = 0; i < size_; ++i) {
        if (candidates_[i] == workers) {
            return &monitors_[i].metrics();
        }
    }
    return nullptr;
}

void Controller::begin_baseline(bool settle) noexcept {
    active_ = best_;
    phase_ = Phase::baseline;
    settling_ = settle ? policy_.settle_rounds : 0;
    rounds_ = 0;
    rate_ = clock_ = 0.0;
    lowest_ = second_lowest_ = std::numeric_limits<double>::infinity();
}

Event Controller::finish_baseline() noexcept {
    // A single descheduled round can depress the EWMA below every other
    // sample. Bound the score by the second lowest rate, without sorting or
    // storing a window. Keep the reported EWMA unmodified.
    if (rounds_ >= 3 && rate_ < second_lowest_) {
        rate_ = second_lowest_;
    }
    rounds_ = 0;
    if (!tested_lower_ && best_ > 0) {
        active_ = best_ - 1;
        threshold_ = rate_ * (1.0 - policy_.down_loss);
    } else if (!tested_higher_ && best_ + 1 < size_) {
        active_ = best_ + 1;
        threshold_ = rate_ * (1.0 + policy_.up_gain);
    } else {
        // Freeze the new baseline. Comparing against a moving average here
        // would hide a slow thermal decline.
        phase_ = Phase::steady;
        rate_streak_ = clock_streak_ = 0;
        return Event::sampled;
    }
    phase_ = Phase::probe;
    settling_ = policy_.settle_rounds;
    rate_ = 0.0;
    votes_ = 0;
    return Event::probe_started;
}

Event Controller::finish_probe() noexcept {
    const bool lower = active_ < best_;
    const bool wins = lower ? rate_ >= threshold_ : rate_ > threshold_;
    if (wins && votes_ > policy_.measure_rounds / 2) {
        best_ = active_;
        // The neighbor we just left has already lost this search.
        tested_lower_ = !lower;
        tested_higher_ = lower;
        begin_baseline(false);
        return Event::committed;
    }
    if (lower) {
        tested_lower_ = true;
    } else {
        tested_higher_ = true;
    }
    begin_baseline(true);
    return Event::probe_rejected;
}

Event Controller::track_steady(double rate, double mhz) noexcept {
    if (size_ == 1) {
        return Event::sampled;
    }
    if (clock_ == 0.0) {
        clock_ = mhz; // telemetry may first become available in steady state
    }
    const bool due = policy_.recheck_rounds && ++rounds_ == policy_.recheck_rounds;
    if (due || (policy_.change_rounds &&
                (sustained(rate, rate_, policy_, rate_streak_, rate_rising_) ||
                 sustained(mhz, clock_, policy_, clock_streak_, clock_rising_)))) {
        tested_lower_ = tested_higher_ = false;
        begin_baseline(false);
        return Event::search_restarted;
    }
    return Event::sampled;
}

Event Controller::observe(Round round) noexcept {
    if (round.workers != workers()) {
        return Event::ignored;
    }
    if (settling_) {
        if (!round.valid()) {
            return Event::ignored;
        }
        --settling_;
        return Event::settling;
    }
    auto& stream = monitors_[active_];
    if (!stream.observe(round)) {
        return Event::ignored;
    }
    const double sample = stream.metrics().gb_s;
    if (phase_ == Phase::steady) {
        return track_steady(sample, round.mhz);
    }

    // Search windows start fresh, independent of historical per-count metrics.
    rate_ = smooth(rate_, sample, policy_.alpha);
    if (phase_ == Phase::baseline) {
        if (sample < lowest_) {
            second_lowest_ = lowest_;
            lowest_ = sample;
        } else if (sample < second_lowest_) {
            second_lowest_ = sample;
        }
        if (round.mhz != 0.0) {
            clock_ = smooth(clock_, round.mhz, policy_.alpha);
        }
    } else if (active_ < best_ ? sample >= threshold_ : sample > threshold_) {
        ++votes_;
    }
    if (++rounds_ < policy_.measure_rounds) {
        return Event::sampled;
    }
    return phase_ == Phase::baseline ? finish_baseline() : finish_probe();
}

} // namespace adl::thermal
