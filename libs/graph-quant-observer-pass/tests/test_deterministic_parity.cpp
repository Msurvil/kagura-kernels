#include "graph_quant_observer/observer.hpp"
#include "graph_quant_observer/pass.hpp"

#include <array>
#include <cassert>
#include <cmath>

namespace test_deterministic_parity {

bool close(float left, float right) {
    return std::fabs(left - right) < 1.0e-7F;
}

}  // namespace test_deterministic_parity

int main() {
    using namespace graph_quant_observer;
    ObserverConfig config;
    config.kind = ObserverKind::Percentile;
    config.percentile = 0.95F;
    config.reservoir_capacity = 8;
    config.seed = 1234U;
    const std::array<float, 20> values{
        -3.0F, -2.5F, -2.0F, -1.5F, -1.0F, -0.5F, 0.0F, 0.5F, 1.0F, 1.5F,
        2.0F, 2.5F, 3.0F, 3.5F, 4.0F, 4.5F, 5.0F, 5.5F, 6.0F, 6.5F};
    auto first = make_observer(config);
    auto second = make_observer(config);
    first->observe(values);
    second->observe(std::span<const float>(values.data(), 7));
    second->observe(std::span<const float>(values.data() + 7, values.size() - 7));
    const QuantizationParams left = first->finalize();
    const QuantizationParams right = second->finalize();
    assert(left.valid && right.valid);
    assert(test_deterministic_parity::close(left.scale, right.scale));
    assert(left.zero_point == right.zero_point);
    assert(test_deterministic_parity::close(left.min_value, right.min_value));

    Graph graph;
    graph.add_node(OpKind::Input, "input", {}, {"x"});
    graph.add_node(OpKind::Relu, "relu", {"x"}, {"y"});
    graph.add_node(OpKind::Output, "output", {"y"}, {"out"});
    PassConfig pass_config;
    pass_config.observe_ops = {OpKind::Relu};
    CalibrationObserverPass pass(pass_config);
    const CalibrationSample sample{"y", values};
    const auto first_result = pass.run(graph, std::span<const CalibrationSample>(&sample, 1));
    const auto second_result = pass.run(graph, std::span<const CalibrationSample>(&sample, 1));
    assert(first_result.observers_inserted == 1);
    assert(second_result.observers_inserted == 0);
    return 0;
}
