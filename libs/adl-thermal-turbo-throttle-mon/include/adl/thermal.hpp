// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace adl::thermal {

// Total useful bytes across all workers, one wall-clock interval, and optional
// mean effective MHz across the active workers. Zero MHz means unavailable.
struct Round {
    std::uint32_t workers;
    std::uint64_t bytes;
    std::uint64_t elapsed_ns;
    double mhz = 0.0;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] double gb_per_second() const noexcept;
};

struct Metrics {
    std::uint32_t workers = 0;
    std::uint64_t samples = 0;
    double gb_s = 0.0;
    double ewma_gb_s = 0.0;
    double mhz = 0.0;
    double ewma_mhz = 0.0;
    double peak_ewma_mhz = 0.0;

    // Signed fractional change from this worker count's best smoothed clock.
    [[nodiscard]] double frequency_drift() const noexcept;
};

// A single worker count per stream, bound on the first valid observation.
class Monitor {
public:
    Monitor() = default;
    explicit Monitor(double alpha);
    [[nodiscard]] bool observe(Round round) noexcept;
    [[nodiscard]] const Metrics& metrics() const noexcept { return metrics_; }
    void reset() noexcept { metrics_ = {}; }

private:
    double alpha_ = 0.25;
    Metrics metrics_{};
};

struct Policy {
    double alpha = 0.25;             // EWMA weight of the newest round
    double up_gain = 0.04;           // require >4% to use more workers
    double down_loss = 0.01;         // tolerate up to 1% loss to free workers
    std::uint32_t settle_rounds = 4; // skip after startup and each count change
    std::uint32_t measure_rounds = 12;
    std::uint32_t recheck_rounds = 256; // steady rounds, zero disables timer
    double change_fraction = 0.10;
    std::uint32_t change_rounds = 4; // sustained rate/clock shift, zero disables
};

enum class Phase { baseline, probe, steady };
enum class Event {
    ignored,        // invalid or out-of-order input, no state change
    settling,       // discarded during warmup
    sampled,
    probe_started,
    probe_rejected,
    committed,
    search_restarted
};

// Single writer. Feed one observation after each joined round. All storage
// is owned by the controller, including a copy of the candidate list.
class Controller {
public:
    static constexpr std::size_t max_candidates = 32;

    // Defaults to {12, 14, 16}, starting at 16.
    explicit Controller(Policy policy = {});
    Controller(std::span<const std::uint32_t> candidates, std::uint32_t initial,
               Policy policy = {});

    [[nodiscard]] Event observe(Round round) noexcept;
    void reset() noexcept;
    [[nodiscard]] std::uint32_t workers() const noexcept { return candidates_[active_]; }
    [[nodiscard]] std::uint32_t best_workers() const noexcept { return candidates_[best_]; }
    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    // Null for an unknown count. Settling samples never enter these metrics.
    [[nodiscard]] const Metrics* metrics(std::uint32_t workers) const noexcept;

private:
    void begin_baseline(bool settle) noexcept;
    Event finish_baseline() noexcept;
    Event finish_probe() noexcept;
    Event track_steady(double rate, double mhz) noexcept;

    Policy policy_;
    std::array<std::uint32_t, max_candidates> candidates_{};
    std::array<Monitor, max_candidates> monitors_{};
    std::size_t size_ = 0;
    std::size_t initial_ = 0;
    std::size_t best_ = 0;
    std::size_t active_ = 0;
    Phase phase_ = Phase::baseline;
    bool tested_lower_ = false;
    bool tested_higher_ = false;
    std::uint32_t settling_ = 0;
    std::uint32_t rounds_ = 0;
    std::uint32_t votes_ = 0;
    double rate_ = 0.0;
    double clock_ = 0.0;
    double lowest_ = 0.0;
    double second_lowest_ = 0.0;
    double threshold_ = 0.0;
    std::uint32_t rate_streak_ = 0;
    std::uint32_t clock_streak_ = 0;
    bool rate_rising_ = false;
    bool clock_rising_ = false;
};

} // namespace adl::thermal
