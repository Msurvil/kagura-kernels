#include "jitter_canary/probe.hpp"

#include <algorithm>
#include <stdexcept>

namespace jitter_canary {

JitterCanaryProbe::JitterCanaryProbe(ProbeConfig config) : config_(config) {
    using namespace std::chrono_literals;
    if (config.period < 1ms || config.period > 5ms) {
        throw std::invalid_argument("period must be between 1 and 5 milliseconds");
    }
    if (config.window_size == 0 || config.window_size > max_window_size) {
        throw std::invalid_argument("window_size must be between 1 and 1024");
    }
    if (config.min_workers == 0 || config.min_workers > config.max_workers) {
        throw std::invalid_argument("expected 1 <= min_workers <= max_workers");
    }
    if (config.clean_windows == 0) {
        throw std::invalid_argument("clean_windows must be positive");
    }
    clear_history();
}

bool JitterCanaryProbe::inject_jitter(std::uint64_t jitter_us) noexcept {
    if (writer_.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    record(jitter_us);
    writer_.clear(std::memory_order_release);
    return true;
}

bool JitterCanaryProbe::reset() noexcept {
    if (writer_.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    clear_history();
    writer_.clear(std::memory_order_release);
    return true;
}

void JitterCanaryProbe::clear_history() noexcept {
    next_ = 0;
    filled_ = 0;
    high_ticks_left_ = 0;
    clean_ticks_ = 0;
    current_ = {};
    current_.recommended_workers = config_.max_workers;
    publish();
}

void JitterCanaryProbe::record(std::uint64_t jitter_us) noexcept {
    // Keep the arrival order and a sorted copy. Removing any one equal
    // value preserves the multiset even when many ticks are identical.
    auto first = ordered_.begin();
    auto end = first + filled_;
    if (filled_ == config_.window_size) {
        const auto expired = std::lower_bound(first, end, history_[next_]);
        std::move(expired + 1, end, expired);
        --end;
    } else {
        ++filled_;
    }
    const auto pos = std::lower_bound(first, end, jitter_us);
    std::move_backward(pos, end, end + 1);
    *pos = jitter_us;
    history_[next_] = jitter_us;
    next_ = (next_ + 1) % config_.window_size;

    // Nearest rank, including the partial window at startup.
    const auto percentile = [this](std::size_t percent) {
        return ordered_[(percent * filled_ - 1) / 100];
    };
    ++current_.sample_count;
    current_.last_jitter_us = jitter_us;
    current_.p50_us = percentile(50);
    current_.p95_us = percentile(95);
    current_.p99_us = percentile(99);
    adjust_workers();
    publish();
}

void JitterCanaryProbe::adjust_workers() noexcept {
    auto& workers = current_.recommended_workers;
    if (current_.p99_us > config_.threshold_us) {
        clean_ticks_ = 0;
        // Cut on the crossing, then once per window of sustained overload.
        if (high_ticks_left_ == 0) {
            workers = std::max(config_.min_workers, workers / 2);
            high_ticks_left_ = config_.window_size;
        }
        --high_ticks_left_;
    } else {
        high_ticks_left_ = 0;
        const auto required = std::uint64_t{config_.clean_windows} * config_.window_size;
        if (workers < config_.max_workers && ++clean_ticks_ == required) {
            ++workers;
            clean_ticks_ = 0;
        }
    }
}

void JitterCanaryProbe::publish() noexcept {
    const auto generation = published_.load(std::memory_order_relaxed) + 1;
    auto& slot = slots_[generation & 1u];
    slot.sample_count.store(current_.sample_count, std::memory_order_release);
    slot.last_jitter_us.store(current_.last_jitter_us, std::memory_order_release);
    slot.p50_us.store(current_.p50_us, std::memory_order_release);
    slot.p95_us.store(current_.p95_us, std::memory_order_release);
    slot.p99_us.store(current_.p99_us, std::memory_order_release);
    slot.recommended_workers.store(current_.recommended_workers, std::memory_order_release);
    published_.store(generation, std::memory_order_release);
}

} // namespace jitter_canary
