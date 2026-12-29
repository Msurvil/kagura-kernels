#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace mxfp4 {

inline constexpr std::uint64_t gib = std::uint64_t{1} << 30;

struct ExpertKey {
    std::uint32_t layer;
    std::uint32_t expert_id;
    auto operator<=>(const ExpertKey&) const = default;
};

struct Interval {
    double lower;
    double upper;
};

struct Candidate {
    std::uint32_t layer;
    std::uint32_t expert_id;
    double p;
    double delta_kld;
    std::uint64_t delta_bytes;
    std::optional<double> variance{};
    std::optional<Interval> confidence{};

    [[nodiscard]] constexpr ExpertKey key() const { return {layer, expert_id}; }
};

struct LayerLimit {
    std::uint32_t layer;
    std::size_t min_promoted = 0;
    std::size_t max_promoted = std::numeric_limits<std::size_t>::max();
};

enum class Strategy { routing, kld, gradient, exact };
inline constexpr std::array strategies{
    Strategy::routing, Strategy::kld, Strategy::gradient, Strategy::exact
};

struct Selection {
    // Canonical order. Copy the keys before the next operation on this selector.
    std::span<const ExpertKey> promoted;
    std::uint64_t bytes;
    double kl_reduction;

    [[nodiscard]] double kl_per_gib() const {
        return bytes ? kl_reduction / (static_cast<double>(bytes) / gib) : 0.0;
    }
};

struct Comparison {
    Strategy strategy;
    std::size_t count;
    std::uint64_t bytes;
    double kl_reduction;
    double kl_per_gib;
};

struct Drift {
    std::size_t trials = 32;
    std::uint64_t seed = 42;
    double routing_radius = 0.1;
    double kld_radius = 0.1;
    double uncertainty_scale = 1.0;
};

struct Stability {
    double mean_jaccard;
    double min_jaccard;
    double worst_regret;
};

class UpgradeSelector {
public:
    // Copies the inputs. The memory limit applies to the exact DP workspace.
    explicit UpgradeSelector(std::span<const Candidate> candidates,
                             std::span<const LayerLimit> limits = {},
                             std::size_t max_dp_bytes = 256 * 1024 * 1024);
    ~UpgradeSelector();
    UpgradeSelector(UpgradeSelector&&) noexcept;
    UpgradeSelector& operator=(UpgradeSelector&&) noexcept;

    // Optional. Preallocate for allocation-free solves through this budget.
    void prepare_exact(std::uint64_t budget);
    [[nodiscard]] Selection select(Strategy strategy, std::uint64_t budget);
    [[nodiscard]] std::array<Comparison, strategies.size()> compare(std::uint64_t budget);
    [[nodiscard]] Stability analyze(Strategy strategy, std::uint64_t budget, Drift drift = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mxfp4
