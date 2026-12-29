#include "pe_tile/calibrator.hpp"
#include "pe_tile/gemv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace pe_tile {

WorkerCalibrator::WorkerCalibrator(double alpha) : alpha_(alpha) {
    if (!(alpha > 0.0 && alpha <= 1.0)) {
        throw std::invalid_argument("EWMA alpha must be in (0, 1]");
    }
}

bool WorkerCalibrator::observe(std::size_t rows, double elapsed_us) noexcept {
    if (rows == 0 || !(elapsed_us > 0.0)) {
        return false;
    }
    const double rate = static_cast<double>(rows) / elapsed_us;
    if (!(rate > 0.0) || !std::isfinite(rate)) {
        return false;
    }
    speed_ = speed_ == 0.0 ? rate : std::lerp(speed_, rate, alpha_);
    return true;
}

double WorkerCalibrator::probe(std::size_t products_per_tile) {
    if (products_per_tile == 0) {
        throw std::invalid_argument("a probe needs at least one product");
    }
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t rows = 32;
    constexpr std::size_t cols = 256;
    alignas(64) std::array<float, rows * cols> a;
    alignas(64) std::array<float, cols> x;
    alignas(64) std::array<float, rows> y;
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 37) * 0.03125f - 0.5f;
    }
    for (std::size_t j = 0; j < cols; ++j) {
        x[j] = static_cast<float>(j % 19) * 0.0625f - 0.5f;
    }
    const auto kernel = select_gemv();
    kernel(a.data(), x.data(), y.data(), rows, cols);
    // Median time per logical tile rejects brief interruptions. Batch
    // short products to amortize timer overhead even on fast workers.
    std::array<double, 5> samples{};
    for (double& us : samples) {
        std::size_t tiles = 0;
        const auto start = Clock::now();
        do {
            for (int i = 0; i < 4; ++i) {
                for (std::size_t n = 0; n < products_per_tile; ++n) {
                    kernel(a.data(), x.data(), y.data(), rows, cols);
                    [[maybe_unused]] volatile float consumed = y[n % rows];
                }
            }
            tiles += 4;
            us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        } while (us < 40.0);
        us /= static_cast<double>(tiles);
    }
    std::sort(samples.begin(), samples.end());
    observe(rows, samples[samples.size() / 2]);
    return speed_;
}

Team classify(std::span<const WorkerCalibrator> workers,
              std::span<std::size_t> slots, double min_ratio) {
    if (workers.empty() || slots.size() < workers.size() ||
        !(min_ratio >= 1.0 && min_ratio <= 4.0)) {
        throw std::invalid_argument("invalid workers, slots or tier threshold");
    }
    double low = workers.front().rows_per_us();
    double high = low;
    for (const auto& worker : workers) {
        const double rate = worker.rows_per_us();
        if (rate == 0.0) {
            throw std::invalid_argument("all workers need a throughput sample");
        }
        low = std::min(low, rate);
        high = std::max(high, rate);
    }

    // Bounded one-dimensional two-means, seeded by the extreme rates.
    // Retain the cutoff used to form the final pair of means.
    double cutoff = 0.0;
    std::size_t p = workers.size();
    for (int pass = 0; pass < 16 && low < high; ++pass) {
        cutoff = std::midpoint(low, high);
        if (cutoff == high) {
            cutoff = low;
        }
        p = 0;
        std::size_t e = 0;
        double slow = 0.0;
        double fast = 0.0;
        for (const auto& worker : workers) {
            const double rate = worker.rows_per_us();
            if (rate > cutoff) {
                fast += (rate - fast) / static_cast<double>(++p);
            } else {
                slow += (rate - slow) / static_cast<double>(++e);
            }
        }
        if (low == slow && high == fast) {
            break;
        }
        low = slow;
        high = fast;
    }

    const double ratio = high / low;
    if (ratio < min_ratio || p == workers.size()) {
        std::iota(slots.begin(), slots.begin() + workers.size(), std::size_t{0});
        return {workers.size(), 0, 1.0};
    }
    std::size_t fast = 0;
    std::size_t slow = p;
    for (std::size_t i = 0; i < workers.size(); ++i) {
        slots[i] = workers[i].rows_per_us() > cutoff ? fast++ : slow++;
    }
    return {p, workers.size() - p, std::clamp(ratio, 1.0, 4.0)};
}

} // namespace pe_tile
