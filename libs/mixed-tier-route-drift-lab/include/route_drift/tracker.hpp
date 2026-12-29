#pragma once

#include "route_drift/metrics.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace route_drift {

inline constexpr std::size_t layer_count = 40;
inline constexpr std::array margin_edges{0.01, 0.05, 0.1, 0.25, 0.5};

struct FlipCount {
    std::size_t samples{};
    std::size_t flips{};

    [[nodiscard]] std::optional<double> probability() const noexcept;
};

class MarginStats {
public:
    [[nodiscard]] FlipCount total() const noexcept { return total_; }
    [[nodiscard]] double mean_margin() const noexcept { return scale_ * mean_; }
    [[nodiscard]] std::optional<double> correlation() const noexcept;
    [[nodiscard]] std::span<const FlipCount> bins() const noexcept { return bins_; }

private:
    FlipCount total_{};
    std::array<FlipCount, margin_edges.size() + 1> bins_{};
    double scale_{};
    double mean_{};
    double m2_{};
    double covariance_{};

    void observe(double margin, bool flipped) noexcept;
    friend class DriftTracker;
};

struct TokenHistory {
    double cumulative_divergence{};
    std::size_t flips{};
    bool previous_flip{};
};

struct LayerSummary {
    std::size_t layer{};
    Metrics mean{};
    double divergence{};
    double cumulative_divergence{};
    double delta{};
    bool spike{};
    std::optional<double> amplification;
    double ever_flip_rate{};
    MarginStats margins{};
    FlipCount after_flip{};
    FlipCount after_stable{};

    // Difference in flip probability conditioned on the previous layer's set change.
    [[nodiscard]] std::optional<double> cascade_gap() const noexcept;
};

struct TrackerOptions {
    double persistence{0.9};
    double spike_threshold{0.05};
    Backend backend{Backend::automatic};
};

// Keep token order and K fixed throughout a run. Storage is allocated at construction.
class DriftTracker {
public:
    explicit DriftTracker(std::size_t tokens, TrackerOptions options = {});
    const LayerSummary& push_layer(std::span<const Route> baseline,
                                   std::span<const Route> quantized,
                                   std::span<Metrics> per_token = {});
    void reset() noexcept;

    [[nodiscard]] std::span<const LayerSummary> layers() const noexcept {
        return {layers_.data(), used_};
    }
    [[nodiscard]] std::span<const TokenHistory> histories() const noexcept { return histories_; }
    [[nodiscard]] const MarginStats& margins() const noexcept { return margins_; }

private:
    TrackerOptions options_;
    std::vector<TokenHistory> histories_;
    std::array<LayerSummary, layer_count> layers_{};
    MarginStats margins_{};
    std::size_t used_{};
    std::size_t k_{};
};

} // namespace route_drift
