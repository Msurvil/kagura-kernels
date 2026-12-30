#include "graph_quant_observer/pass.hpp"

#include <array>
#include <cassert>

namespace test_graph_rewrite {

const graph_quant_observer::Node* find_observer(const graph_quant_observer::Graph& graph) {
    for (const auto& node : graph.nodes()) {
        if (node.op == graph_quant_observer::OpKind::Observer) {
            return &node;
        }
    }
    return nullptr;
}

const graph_quant_observer::Node* find_quantize(const graph_quant_observer::Graph& graph) {
    for (const auto& node : graph.nodes()) {
        if (node.op == graph_quant_observer::OpKind::Quantize) {
            return &node;
        }
    }
    return nullptr;
}

}  // namespace test_graph_rewrite

int main() {
    using namespace graph_quant_observer;
    Graph graph;
    graph.add_node(OpKind::Input, "input", {}, {"x"});
    const NodeId activation = graph.add_node(OpKind::Relu, "relu", {"x"}, {"y"});
    graph.add_node(OpKind::Quantize, "quant", {"y"}, {"q"});
    graph.add_node(OpKind::Output, "output", {"q"}, {"out"});

    PassConfig config;
    config.observe_ops = {OpKind::Relu};
    config.observer.kind = ObserverKind::MinMax;
    CalibrationObserverPass pass(config);
    const std::array<float, 4> values{0.0F, 0.25F, 1.0F, 2.0F};
    const CalibrationSample sample{"y", values};
    const PassResult result = pass.run(graph, std::span<const CalibrationSample>(&sample, 1));
    assert(result.observers_inserted == 1);
    assert(result.tensors_calibrated == 1);
    assert(result.scales_folded == 1);
    assert(graph.find_node(activation) != nullptr);
    const Node* observer = test_graph_rewrite::find_observer(graph);
    const Node* quantize = test_graph_rewrite::find_quantize(graph);
    assert(observer != nullptr && quantize != nullptr);
    assert(observer->inputs.size() == 1 && observer->inputs.front() == "y");
    assert(quantize->inputs.size() == 1 && quantize->inputs.front() == observer->outputs.front());
    assert(quantize->scale_folded && quantize->quantization.valid);
    return 0;
}
