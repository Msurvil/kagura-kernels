// SPDX-License-Identifier: MIT
#include "doorbell/doorbell.hpp"
#include "backoff.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <limits>
#include <optional>
#include <thread>

namespace doorbell {
namespace {

using Clock = std::chrono::steady_clock;
enum class Stage { Hot, Backoff, Probe, Final };

constexpr std::uint64_t to_ns(std::uint64_t us) noexcept {
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    return us > limit / 1000 ? limit : us * 1000;
}

} // namespace

void LatencyHistogram::record(std::uint64_t ns) noexcept {
    const auto bits = static_cast<unsigned>(std::bit_width(ns));
    const auto shift = bits > 6 ? bits - 6 : 0;
    const auto index = static_cast<std::size_t>(shift * 32 + (ns >> shift));
    ++bins_[index];
    ++count_;
    max_ = std::max(max_, ns);
}

std::uint64_t LatencyHistogram::percentile(unsigned percent) const noexcept {
    if (count_ == 0) return 0;
    // Nearest rank, splitting the multiplication to avoid overflow.
    auto rank = (count_ / 100) * percent + ((count_ % 100) * percent + 99) / 100;
    for (std::size_t i = 0; i < bins_.size(); ++i) {
        if (rank > bins_[i]) {
            rank -= bins_[i];
            continue;
        }
        const auto shift = i < 64 ? 0 : i / 32 - 1;
        const auto low = static_cast<std::uint64_t>(i - shift * 32) << shift;
        const auto high = low | ((std::uint64_t{1} << shift) - 1);
        return std::min(high, max_);
    }
    return max_;
}

LatencySummary LatencyHistogram::summary() const noexcept {
    return {count_, percentile(50), percentile(95), percentile(99), max_};
}

void LatencyHistogram::reset() noexcept {
    bins_.fill(0);
    count_ = max_ = 0;
}

AdaptiveWaiter::AdaptiveWaiter(const DoorbellSlot& slot, WaitConfig config, WaitHooks hooks) noexcept
    : slot_(slot), config_(config), hooks_(hooks),
      waitpkg_(config.enable_waitpkg && waitpkg_supported()) {}

Diagnostics AdaptiveWaiter::diagnostics() const noexcept {
    auto result = counters_;
    result.latency = histogram_.summary();
    return result;
}

void AdaptiveWaiter::reset_diagnostics() noexcept {
    counters_ = {};
    histogram_.reset();
}

WaitStatus AdaptiveWaiter::wait_until(std::uint64_t target_seq, std::uint64_t timeout_us) noexcept {
    const auto budget = to_ns(timeout_us);
    const auto hot_end = to_ns(config_.hot_spin_us);
    const auto backoff_end = to_ns(config_.tpause_us);
    const auto interval = to_ns(config_.probe_interval_us);
    const auto sleep = to_ns(config_.sleep_us);
    Stage stage = Stage::Hot;
    std::uint64_t next_probe = 0;
    const auto start = Clock::now();

    const auto elapsed = [&]() noexcept {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    };
    const auto ready = [&]() noexcept {
        return reached(slot_.seq.load(std::memory_order_acquire), target_seq);
    };
    const auto finish = [&](WaitStatus status) noexcept {
        histogram_.record(elapsed());
        if (status == WaitStatus::Ready) {
            switch (stage) {
            case Stage::Hot:     ++counters_.stage1_hits; break;
            case Stage::Backoff: ++counters_.stage2_hits; break;
            case Stage::Probe:   ++counters_.stage3_hits; break;
            case Stage::Final:   ++counters_.stage4_hits; break;
            }
        } else if (status == WaitStatus::Timeout) {
            ++counters_.timeouts;
        } else {
            ++counters_.errors;
        }
        return status;
    };
    const auto probe = [&]() noexcept {
        if (!hooks_.probe_fn) return ProbeResult::Pending;
        ++counters_.probes;
        return hooks_.probe_fn(hooks_.context);
    };
    // A driver callback can itself cause submission or be descheduled.
    // Always acquire again, even if the event was still pending.
    const auto resolve = [&](ProbeResult result) noexcept -> std::optional<WaitStatus> {
        const bool published = ready();
        if (result == ProbeResult::Error) return WaitStatus::ProbeError;
        if (published) return WaitStatus::Ready;
        if (result == ProbeResult::Complete) return WaitStatus::ProtocolError;
        return std::nullopt;
    };

    for (;;) {
        if (ready()) return finish(WaitStatus::Ready);
        const auto now = elapsed();
        if (now >= budget) break;
        if (now < hot_end) {
            detail::pause_once();
        } else if (now < backoff_end) {
            if (stage != Stage::Backoff) {
                stage = Stage::Backoff;
                ++counters_.stage2_entries;
            }
            if (waitpkg_) {
                detail::timed_pause(config_.tpause_cycles);
            } else {
                for (int i = 0; i < 8; ++i) detail::pause_once();
            }
        } else {
            if (stage != Stage::Probe) {
                stage = Stage::Probe;
                ++counters_.stage3_entries;
            }
            auto after = now;
            if (hooks_.probe_fn && now >= next_probe) {
                if (auto status = resolve(probe())) return finish(*status);
                after = elapsed();
                if (after >= budget) break;
                next_probe = after + interval;
            }
            if (sleep == 0) {
                std::this_thread::yield();
            } else {
                auto delay = std::min(sleep, budget - after);
                if (hooks_.probe_fn && next_probe > after) {
                    delay = std::min(delay, next_probe - after);
                }
                std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            }
        }
    }

    stage = Stage::Final;
    ++counters_.stage4_entries;
    if (ready()) return finish(WaitStatus::Ready);
    if (auto status = resolve(probe())) return finish(*status);
    if (hooks_.block_fn) {
        ++counters_.blocks;
        if (auto status = resolve(hooks_.block_fn(hooks_.context))) return finish(*status);
        if (auto status = resolve(probe())) return finish(*status);
    }
    // The last acquire inside resolve is the timeout's observation point.
    return finish(WaitStatus::Timeout);
}

} // namespace doorbell
