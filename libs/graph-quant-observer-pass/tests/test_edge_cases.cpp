#include "graph_quant_observer/observer.hpp"
#include "graph_quant_observer/pass.hpp"

#include <array>
#include <cassert>
#include <limits>

int main() {
    using namespace graph_quant_observer;
    const std::array<float, 2> invalid{
        std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()};
    for (const ObserverKind kind : {ObserverKind::MinMax, ObserverKind::Percentile,
                                    ObserverKind::Mse}) {
        ObserverConfig config;
        config.kind = kind;
        auto observer = make_observer(config);
        observer->observe(invalid);
        assert(observer->sample_count() == 0);
        assert(!observer->finalize().valid);
    }

    ObserverConfig constant_config;
    constant_config.kind = ObserverKind::MinMax;
    constant_config.mode = QuantizationMode::Asymmetric;
    auto constant = make_observer(constant_config);
    const std::array<float, 3> constant_values{4.0F, 4.0F, 4.0F};
    constant->observe(constant_values);
    const QuantizationParams constant_params = constant->finalize();
    assert(constant_params.valid);
    assert(constant_params.scale == 1.0F);

    Graph graph;
    graph.add_node(OpKind::Input, "input", {}, {"x"});
    PassConfig pass_config;
    pass_config.observe_ops = {OpKind::Relu};
    CalibrationObserverPass pass(pass_config);
    const auto result = pass.run(graph, {});
    assert(result.observers_inserted == 0);
    assert(graph.nodes().size() == 1);
    return 0;
}
