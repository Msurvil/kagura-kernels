#pragma once

#include "pe_tile/splitter.hpp"

#include <cstddef>
#include <span>

namespace pe_tile {

// One writer per worker. Read or classify a group only between jobs.
class WorkerCalibrator {
public:
    WorkerCalibrator() = default;
    explicit WorkerCalibrator(double alpha);

    // Run a short, warmed GEMV probe on the calling thread. A logical tile
    // may include multiple products when modeling a more expensive worker.
    double probe(std::size_t products_per_tile = 1);

    // Feed completed work and its compute time, excluding idle time.
    // Invalid samples leave the EWMA unchanged and return false.
    bool observe(std::size_t rows, double elapsed_us) noexcept;
    [[nodiscard]] double rows_per_us() const noexcept { return speed_; }

private:
    double alpha_ = 0.25;
    double speed_ = 0.0;
};

// Split positive rates into two clusters. slots[i] maps input worker i to
// its splitter slot. Close clusters collapse into one uniform P tier.
[[nodiscard]] Team classify(std::span<const WorkerCalibrator> workers,
                            std::span<std::size_t> slots, double min_ratio = 1.12);

} // namespace pe_tile
