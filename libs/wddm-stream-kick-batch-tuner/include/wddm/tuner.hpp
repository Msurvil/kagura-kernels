#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace wddm {

using Nanoseconds = std::uint64_t;
inline constexpr std::size_t layer_count = 40;
inline constexpr std::array<std::size_t, 6> intervals{1, 2, 4, 8, 16, 32};

enum class Mode { query, graph };

struct Plan {
    Mode mode;
    std::size_t interval;

    constexpr bool operator==(const Plan&) const = default;

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (mode != Mode::query && mode != Mode::graph) return false;
        for (auto k : intervals) {
            if (interval == k) return true;
        }
        return false;
    }

    // Always include the short final batch.
    [[nodiscard]] constexpr std::size_t batch_size(std::size_t remaining) const {
        if (!valid()) throw std::invalid_argument("invalid kick plan");
        return remaining < interval ? remaining : interval;
    }
};

inline constexpr auto plans = [] {
    std::array<Plan, 2 * intervals.size()> results{};
    std::size_t i = 0;
    for (auto mode : {Mode::query, Mode::graph}) {
        for (auto k : intervals) results[i++] = {mode, k};
    }
    return results;
}();

struct Recommendation {
    Plan plan;
    Nanoseconds median_wall_ns;
};

// One tuner per workload. Feed it complete end-to-end samples, including polling.
class Tuner {
public:
    static constexpr std::size_t window = 9;
    static constexpr std::size_t warmup = 3;
    static constexpr std::size_t probe_period = 8;

    void observe(Plan plan, Nanoseconds wall_ns);

    // Empty until every candidate in the requested scope has a measurement.
    [[nodiscard]] std::optional<Recommendation> best(std::optional<Mode> scope = {}) const;

    // Select the next experiment. Call observe() once per completed experiment.
    [[nodiscard]] Plan next() const;

private:
    struct History {
        std::array<Nanoseconds, window> samples{};
        std::size_t count = 0;
        std::size_t cursor = 0;
        [[nodiscard]] Nanoseconds median() const;
    };
    std::array<History, plans.size()> history_{};
    std::size_t probe_ = 0;
    std::size_t cold_ = plans.size();
    std::size_t until_probe_ = probe_period - 1;
};

} // namespace wddm
