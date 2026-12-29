#pragma once

#include "draft_kl/metrics.hpp"

#include <array>

namespace draft_kl {

struct MonitorConfig {
    std::size_t window_size = 32;
    double ewma_alpha = 0.1;
    double cusum_reference = 0.2;  // Expected KL plus tolerated drift, in nats.
};

struct Summary {
    std::uint64_t count;
    double mean_kl;
    double stddev_kl;
    double mean_jsd;
    double stddev_jsd;
    double top1_rate;
};

// One instance per stream. Summaries include only valid, finite observations.
class DriftMonitor {
public:
    static constexpr std::size_t max_window_size = 1024;

    explicit DriftMonitor(MonitorConfig config = {});
    void update(const Metrics& observation) noexcept;
    void reset() noexcept;
    void reset_detection() noexcept;  // Keep lifetime statistics and error counts.

    [[nodiscard]] Summary lifetime() const noexcept { return total_.summary(); }
    [[nodiscard]] Summary window() const noexcept { return recent_.summary(); }
    [[nodiscard]] double rolling_kl() const noexcept { return recent_.kl.mean; }
    [[nodiscard]] double ewma_kl() const noexcept { return ewma_kl_; }
    [[nodiscard]] double ewma_jsd() const noexcept { return ewma_jsd_; }
    [[nodiscard]] double cusum() const noexcept { return cusum_; }
    [[nodiscard]] std::uint64_t invalid_count() const noexcept { return invalid_; }
    [[nodiscard]] std::uint64_t infinite_kl_count() const noexcept { return infinite_; }

private:
    struct Sample {
        double kl;
        double jsd;
        bool match;
    };
    struct Moments {
        double mean = 0.0;
        double m2 = 0.0;
        void add(double x, double count_after) noexcept;
        [[nodiscard]] bool remove(double x, double count_after) noexcept;
    };
    struct Aggregate {
        std::uint64_t count = 0;
        std::uint64_t matches = 0;
        Moments kl, jsd;
        void add(Sample sample) noexcept;
        [[nodiscard]] bool remove(Sample sample) noexcept;
        [[nodiscard]] Summary summary() const noexcept;
    };

    MonitorConfig config_;
    std::array<Sample, max_window_size> ring_{};
    std::size_t next_ = 0;
    Aggregate total_, recent_, block_;
    double ewma_kl_ = 0.0;
    double ewma_jsd_ = 0.0;
    double cusum_ = 0.0;
    std::uint64_t invalid_ = 0;
    std::uint64_t infinite_ = 0;
};

}  // namespace draft_kl
