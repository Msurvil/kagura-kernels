#include "draft_kl/monitor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace draft_kl {

DriftMonitor::DriftMonitor(MonitorConfig config) : config_(config) {
    if (config.window_size == 0 || config.window_size > max_window_size ||
        !(config.ewma_alpha > 0.0 && config.ewma_alpha <= 1.0) ||
        !std::isfinite(config.cusum_reference) || config.cusum_reference < 0.0) {
        throw std::invalid_argument("Invalid drift monitor configuration");
    }
}

void DriftMonitor::Moments::add(double x, double count_after) noexcept {
    const double delta = x - mean;
    mean += delta / count_after;
    m2 += delta * (x - mean);
}

bool DriftMonitor::Moments::remove(double x, double count_after) noexcept {
    const double delta = x - mean;
    mean -= delta / count_after;
    const double previous = m2;
    m2 = count_after == 1.0 ? 0.0 : (std::max)(0.0, m2 - delta * (x - mean));
    // Subtracting a dominant outlier can erase the remaining variance.
    return m2 < previous * 1e-6;
}

void DriftMonitor::Aggregate::add(Sample sample) noexcept {
    ++count;
    matches += sample.match;
    kl.add(sample.kl, static_cast<double>(count));
    jsd.add(sample.jsd, static_cast<double>(count));
}

bool DriftMonitor::Aggregate::remove(Sample sample) noexcept {
    --count;
    matches -= sample.match;
    const bool refresh_kl = kl.remove(sample.kl, static_cast<double>(count));
    const bool refresh_jsd = jsd.remove(sample.jsd, static_cast<double>(count));
    return refresh_kl || refresh_jsd;
}

Summary DriftMonitor::Aggregate::summary() const noexcept {
    if (count == 0) {
        return {};
    }
    const double divisor = count > 1 ? static_cast<double>(count - 1) : 1.0;
    return {count, kl.mean, std::sqrt(kl.m2 / divisor), jsd.mean,
            std::sqrt(jsd.m2 / divisor), static_cast<double>(matches) / static_cast<double>(count)};
}

void DriftMonitor::update(const Metrics& observation) noexcept {
    if (!observation.valid()) {
        ++invalid_;
        return;
    }
    if (std::isinf(observation.kl)) {
        ++infinite_;
        return;
    }

    const Sample sample{observation.kl, observation.jsd, observation.top1_match};
    const double weight = recent_.count == 0 ? 1.0 : config_.ewma_alpha;
    ewma_kl_ = std::lerp(ewma_kl_, sample.kl, weight);
    ewma_jsd_ = std::lerp(ewma_jsd_, sample.jsd, weight);
    cusum_ = (std::max)(0.0, cusum_ + (sample.kl - config_.cusum_reference));
    total_.add(sample);

    // Accumulate a fresh window alongside the sliding one. At every wrap the
    // two contain the same observations, so we can drop removal roundoff in O(1).
    block_.add(sample);
    if (next_ + 1 == config_.window_size) {
        ring_[next_] = sample;
        recent_ = block_;
        block_ = {};
        next_ = 0;
        return;
    }
    // The wrap above also handles single-sample windows, so removal always
    // leaves at least one observation. Rebuild only after severe cancellation.
    const bool refresh = recent_.count == config_.window_size && recent_.remove(ring_[next_]);
    ring_[next_++] = sample;
    if (refresh) {
        recent_ = block_;
        for (std::size_t i = next_; i < config_.window_size; ++i) {
            recent_.add(ring_[i]);
        }
        return;
    }
    recent_.add(sample);
}

void DriftMonitor::reset_detection() noexcept {
    recent_ = {};
    block_ = {};
    next_ = 0;
    ewma_kl_ = ewma_jsd_ = cusum_ = 0.0;
}

void DriftMonitor::reset() noexcept {
    reset_detection();
    total_ = {};
    invalid_ = infinite_ = 0;
}

}  // namespace draft_kl
