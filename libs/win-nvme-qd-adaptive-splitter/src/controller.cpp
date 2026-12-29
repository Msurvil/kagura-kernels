#include "nvme/controller.hpp"

#include <cmath>

namespace nvme {

double AdaptiveQdController::score(Measurement sample) noexcept {
    // Bound the latency penalty so a long transfer cannot dominate bandwidth.
    const double tail = sample.p99_us / (1000.0 + sample.p99_us);
    return sample.gb_per_s / (1.0 + 0.08 * tail);
}

bool AdaptiveQdController::observe(Measurement sample) noexcept {
    if (!std::isfinite(sample.gb_per_s) || sample.gb_per_s <= 0 ||
        !std::isfinite(sample.p99_us) || sample.p99_us <= 0) return false;

    if (settled()) {
        track(sample);
        return true;
    }

    if (phase_ == Phase::initial || score(sample) > score(estimate_) * 1.01) {
        best_ = next_;
        estimate_ = sample;
    }
    schedule();
    return true;
}

void AdaptiveQdController::track(Measurement sample) noexcept {
    if (next_ != best_) {
        // Require two wins at the probe before discarding the incumbent.
        if (score(sample) > score(estimate_) * 1.01) {
            if (++changes_ == 2) reset();
        } else {
            next_ = best_;
            changes_ = 0;
        }
        return;
    }
    const bool changed = std::abs(sample.gb_per_s - estimate_.gb_per_s) > 0.12 * estimate_.gb_per_s ||
                         std::abs(sample.p99_us - estimate_.p99_us) > 0.20 * estimate_.p99_us;
    if (changed) {
        if (++changes_ == 2) reset();
        return;
    }

    changes_ = 0;
    estimate_.gb_per_s += 0.25 * (sample.gb_per_s - estimate_.gb_per_s);
    estimate_.p99_us += 0.25 * (sample.p99_us - estimate_.p99_us);
    if (++stable_batches_ == 64) {
        stable_batches_ = 0;
        schedule_probe();
    }
}

void AdaptiveQdController::schedule_probe() noexcept {
    // Different workloads can have the same rate and latency at the
    // incumbent. Occasionally check an adjacent width or a nearby depth.
    const auto qd = best_.target_qd;
    const auto bytes = best_.split_bytes;
    do {
        switch (probe_index_) {
        case 0: next_ = {qd, bytes * 2}; break;
        case 1: next_ = {qd, bytes / 2}; break;
        case 2: next_ = {qd + 4, bytes}; break;
        default: next_ = {qd - 4, bytes}; break;
        }
        probe_index_ = (probe_index_ + 1) % 4;
    } while (!next_.valid());
}

void AdaptiveQdController::schedule() noexcept {
    // A round shares a fixed center, so accepting the left probe never
    // changes the location of its right counterpart.
    if (phase_ == Phase::initial) {
        phase_ = Phase::widths;
        center_ = best_;
    }
    for (;;) {
        if (phase_ == Phase::depth) {
            while (cursor_ < 2) {
                const unsigned qd = cursor_++ == 0 ? center_.target_qd - step_ : center_.target_qd + step_;
                if (qd >= min_qd && qd <= max_qd) {
                    next_ = {qd, center_.split_bytes};
                    return;
                }
            }
            center_ = best_;
            cursor_ = 0;
            step_ /= 2;
            if (!step_) phase_ = Phase::recheck;
        } else {
            while (cursor_ < split_sizes.size()) {
                const auto bytes = split_sizes[cursor_++];
                if (bytes != center_.split_bytes) {
                    next_ = {center_.target_qd, bytes};
                    return;
                }
            }
            if (phase_ == Phase::recheck) {
                phase_ = Phase::tracking;
                next_ = best_;
                return;
            }
            center_ = best_;
            cursor_ = 0;
            phase_ = Phase::depth;
        }
    }
}

} // namespace nvme
