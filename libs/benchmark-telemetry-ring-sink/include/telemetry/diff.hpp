// SPDX-License-Identifier: MIT
#pragma once

#include "telemetry/snapshot.hpp"

#include <optional>
#include <vector>

namespace telemetry {

struct Change {
    std::uint64_t before_ns{};
    std::uint64_t after_ns{};
    std::optional<double> delta_pct; // Undefined without samples on both sides.
    bool regressed{};
};

struct StageDiff {
    StageId id{};
    std::uint64_t before_count{};
    std::uint64_t after_count{};
    std::array<Change, percentiles.size()> changes{};

    [[nodiscard]] bool regressed() const noexcept;
    [[nodiscard]] std::string_view status() const noexcept;
};

struct Diff {
    double threshold_pct{};
    std::uint64_t before_dropped{};
    std::uint64_t after_dropped{};
    std::vector<StageDiff> stages;

    [[nodiscard]] bool regressed() const noexcept;
};

[[nodiscard]] Diff compare(const Snapshot& before, const Snapshot& after,
                           double threshold_pct = 5.0);
[[nodiscard]] std::string to_markdown(const Diff& diff);
[[nodiscard]] std::string to_json(const Diff& diff);

} // namespace telemetry
