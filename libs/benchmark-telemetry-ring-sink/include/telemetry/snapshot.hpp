// SPDX-License-Identifier: MIT
#pragma once

#include "telemetry/histogram.hpp"
#include "telemetry/ring.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>

namespace telemetry {

inline constexpr std::array<std::string_view, percentiles.size()> quantile_keys{
    "p50", "p90", "p95", "p99", "p99.9"
};

struct Snapshot {
    std::uint64_t dropped = 0;
    std::map<StageId, Histogram> stages;

    void record(StageId id, std::uint64_t ns) { stages[id].record(ns); }
    void merge(const Snapshot& other);
    [[nodiscard]] bool operator==(const Snapshot&) const = default;
};

[[nodiscard]] std::string stage_name(StageId id);
[[nodiscard]] std::string to_json(const Snapshot& snapshot);
[[nodiscard]] Snapshot snapshot_from_json(std::string_view json);
[[nodiscard]] Snapshot load_snapshot(const std::filesystem::path& path);
void save_snapshot(const std::filesystem::path& path, const Snapshot& snapshot);

} // namespace telemetry
