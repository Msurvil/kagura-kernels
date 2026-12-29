#pragma once

#include "waterfall/model.hpp"

#include <span>
#include <variant>

namespace waterfall {

struct ScaleLane {
    Lane lane;
    double time_factor;
    double work_factor{1.0};
};

struct ScaleStage {
    StageId id;
    double time_factor;
    double work_factor{1.0};
};

struct AddEdge { StageId from, to; };
struct RemoveEdge { StageId from, to; };
// Scale measured time in proportion to the change in a stage's roofline floor.
// Stages without work counters retain their measured time.
struct SetHardware { Hardware peaks; };
using Change = std::variant<ScaleLane, ScaleStage, AddEdge, RemoveEdge, SetHardware>;

struct Wave {
    std::string_view name;
    std::span<const Change> changes;
};

// Rows borrow wave names. Positive savings and gains denote improvements.
struct Row {
    std::string_view name;
    Metrics metrics;
    double saved_ms{};
    double gained_tok_s{};
    double delta_sol_points{};
};

struct Sensitivity {
    Lane lane{};
    double saved_ms{}; // Improvement when the lane gets faster.
    double cost_ms{};  // Penalty when the lane gets slower.
    double width_ms() const noexcept { return saved_ms + cost_ms; }
};
using Tornado = std::array<Sensitivity, lane_count>;

class WaterfallProjector {
public:
    explicit WaterfallProjector(const Round& measured);
    const Round& round() const noexcept { return round_; }
    const Metrics& metrics() const noexcept { return metrics_; }

    // Each wave commits only after validating the edited graph and its makespan.
    Row apply(Wave wave);
    // Writes the current baseline followed by one row per wave. A nonempty
    // rankings buffer receives a tornado for every row, including the baseline.
    void project(std::span<const Wave> waves, std::span<Row> rows,
                 std::span<Tornado> rankings = {}, double fraction = 0.1);
    Tornado tornado(double fraction = 0.1) const;

private:
    Round round_;
    Metrics metrics_;
};

} // namespace waterfall
