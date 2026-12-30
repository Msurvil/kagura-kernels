#include "graph_quant_observer/graph.hpp"
#include "graph_quant_observer/observer.hpp"

#include <array>
#include <cassert>
#include <cmath>

namespace test_boundary_quantization {

bool near(float left, float right) {
    return std::fabs(left - right) < 1.0e-5F;
}

}  // namespace test_boundary_quantization

int main() {
    using namespace graph_quant_observer;
    ObserverConfig config;
    config.mode = QuantizationMode::Asymmetric;
    config.quant_min = 0;
    config.quant_max = 255;
    auto observer = make_observer(config);
    const std::array<float, 3> values{-2.0F, 0.0F, 6.0F};
    observer->observe(values);
    const QuantizationParams params = observer->finalize();
    assert(params.valid);
    assert(params.zero_point >= 0 && params.zero_point <= 255);
    assert(test_boundary_quantization::near(params.min_value, -2.0F));
    assert(test_boundary_quantization::near(params.max_value, 6.0F));

    Graph graph;
    const NodeId first = graph.add_node(OpKind::Input, "input", {}, {"x"});
    const NodeId second = graph.add_node(OpKind::Relu, "relu", {"x"}, {"y"});
    graph.add_node(OpKind::Output, "output", {"y"}, {"out"});
    assert(first != second);
    assert(graph.find_node(9999) == nullptr);
    const auto consumers = graph.consumers_of("y");
    assert(consumers.size() == 1);
    assert(consumers.front() != second);
    Node inserted;
    inserted.op = OpKind::Observer;
    inserted.inputs = {"y"};
    inserted.outputs = {"y.observer"};
    const NodeId inserted_id = graph.insert_node_after(second, inserted);
    assert(inserted_id != 0);
    assert(graph.nodes().size() == 4);
    return 0;
}
