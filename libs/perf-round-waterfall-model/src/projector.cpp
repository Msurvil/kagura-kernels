#include "waterfall/projector.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace waterfall {
namespace {

void check_factor(double factor) {
    if (!std::isfinite(factor) || factor < 0.0) {
        throw std::invalid_argument("scale factors must be finite and nonnegative");
    }
}

void scale(Stage& stage, double time_factor, double work_factor) {
    stage.ms *= time_factor;
    auto& work = stage.work;
    work.hbm_bytes *= work_factor;
    work.ddr5_bytes *= work_factor;
    work.pcie_bytes *= work_factor;
    work.nvme_bytes *= work_factor;
    work.flops *= work_factor;
}

void edit(Round& next, std::array<bool, max_stages>& changed, const Change& change) {
    std::visit([&](const auto& op) {
        using Op = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<Op, AddEdge>) {
            next.add_edge(op.from, op.to);
        } else if constexpr (std::is_same_v<Op, RemoveEdge>) {
            next.remove_edge(op.from, op.to);
        } else if constexpr (std::is_same_v<Op, SetHardware>) {
            for (StageId i = 0; i < next.size(); ++i) {
                Stage& stage = next.stage(i);
                const double old_floor = roofline(next.hardware, stage.work).ms;
                const double new_floor = roofline(op.peaks, stage.work).ms;
                if (old_floor > 0.0) {
                    stage.ms *= new_floor / old_floor;
                }
            }
            next.hardware = op.peaks;
            changed.fill(true);
        } else {
            check_factor(op.time_factor);
            check_factor(op.work_factor);
            if constexpr (std::is_same_v<Op, ScaleStage>) {
                scale(next.stage(op.id), op.time_factor, op.work_factor);
                changed[op.id] = true;
            } else {
                lane_name(op.lane);
                for (StageId i = 0; i < next.size(); ++i) {
                    Stage& stage = next.stage(i);
                    if (stage.lane == op.lane) {
                        scale(stage, op.time_factor, op.work_factor);
                        changed[i] = true;
                    }
                }
            }
        }
    }, change);
}

} // namespace

WaterfallProjector::WaterfallProjector(const Round& measured)
    : round_(measured), metrics_(evaluate(measured).metrics) {}

Row WaterfallProjector::apply(Wave wave) {
    Round next = round_;
    std::array<bool, max_stages> changed{};
    for (const Change& change : wave.changes) {
        edit(next, changed, change);
    }
    // Apply floors once, after all counter, peak and time edits in this wave.
    for (StageId i = 0; i < next.size(); ++i) {
        if (changed[i]) {
            Stage& stage = next.stage(i);
            stage.ms = std::max(stage.ms, roofline(next.hardware, stage.work).ms);
        }
    }
    const Metrics result = evaluate(next).metrics;
    if (result.round_ms > metrics_.round_ms) {
        throw std::invalid_argument("wave increases round time");
    }
    Row row{wave.name, result, metrics_.round_ms - result.round_ms,
            result.tok_s - metrics_.tok_s, result.sol_percent - metrics_.sol_percent};
    round_ = next;
    metrics_ = result;
    return row;
}

void WaterfallProjector::project(std::span<const Wave> waves, std::span<Row> rows,
                                 std::span<Tornado> rankings, double fraction) {
    if (rows.size() <= waves.size() || (!rankings.empty() && rankings.size() <= waves.size())) {
        throw std::length_error("output needs space for baseline and all waves");
    }
    rows[0] = {"Baseline", metrics_};
    if (!rankings.empty()) {
        rankings[0] = tornado(fraction);
    }
    for (std::size_t i = 0; i < waves.size(); ++i) {
        rows[i + 1] = apply(waves[i]);
        if (!rankings.empty()) {
            rankings[i + 1] = tornado(fraction);
        }
    }
}

Tornado WaterfallProjector::tornado(double fraction) const {
    if (!(fraction >= 0.0 && fraction < 1.0)) {
        throw std::invalid_argument("sensitivity fraction must be in [0, 1)");
    }
    Tornado result{};
    for (std::size_t i = 0; i < lane_count; ++i) {
        const auto lane = static_cast<Lane>(i);
        Round faster = round_;
        Round slower = round_;
        for (StageId id = 0; id < round_.size(); ++id) {
            const auto& stage = round_.stage(id);
            if (stage.lane == lane) {
                // An inconsistent measurement above 100% SOL has no additional headroom.
                const double floor = std::min(stage.ms, roofline(round_.hardware, stage.work).ms);
                faster.stage(id).ms = std::max(floor, stage.ms * (1.0 - fraction));
                slower.stage(id).ms = stage.ms * (1.0 + fraction);
            }
        }
        const Sensitivity impact{lane, metrics_.round_ms - evaluate(faster).metrics.round_ms,
                                 evaluate(slower).metrics.round_ms - metrics_.round_ms};
        // Stable insertion sort keeps enum order for equal widths.
        std::size_t pos = i;
        while (pos && result[pos - 1].width_ms() < impact.width_ms()) {
            result[pos] = result[pos - 1];
            --pos;
        }
        result[pos] = impact;
    }
    return result;
}

} // namespace waterfall
