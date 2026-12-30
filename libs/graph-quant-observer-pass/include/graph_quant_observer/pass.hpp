#pragma once

#include "graph_quant_observer/graph.hpp"

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

namespace graph_quant_observer {

struct CalibrationSample {
    std::string_view tensor;
    std::span<const float> values;
};

struct PassConfig {
    ObserverConfig observer{};
    std::vector<OpKind> observe_ops;
    bool fold_into_quantize{true};
};

struct PassResult {
    std::size_t observers_inserted{0};
    std::size_t tensors_calibrated{0};
    std::size_t scales_folded{0};
};

class CalibrationObserverPass {
public:
    explicit CalibrationObserverPass(PassConfig config = {});

    [[nodiscard]] PassResult run(Graph& graph,
                                 std::span<const CalibrationSample> samples) const;
    [[nodiscard]] const PassConfig& config() const noexcept { return config_; }

private:
    [[nodiscard]] bool observes(OpKind op) const noexcept;
    PassConfig config_;
};

}  // namespace graph_quant_observer
