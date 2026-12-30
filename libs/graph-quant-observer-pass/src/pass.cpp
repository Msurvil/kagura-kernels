#include "graph_quant_observer/pass.hpp"

#include "graph_quant_observer/observer.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace graph_quant_observer {
namespace {

struct ProducerSnapshot {
    NodeId id{0};
    OpKind op{OpKind::Custom};
    std::string name;
    std::vector<std::string> outputs;
};

bool is_default_activation(OpKind op) noexcept {
    switch (op) {
    case OpKind::Conv:
    case OpKind::MatMul:
    case OpKind::Relu:
    case OpKind::Add:
    case OpKind::Mul:
    case OpKind::Activation:
    case OpKind::Custom:
        return true;
    case OpKind::Input:
    case OpKind::Constant:
    case OpKind::Observer:
    case OpKind::Quantize:
    case OpKind::Dequantize:
    case OpKind::Output:
    default:
        return false;
    }
}

}  // namespace

CalibrationObserverPass::CalibrationObserverPass(PassConfig config) : config_(std::move(config)) {}

bool CalibrationObserverPass::observes(OpKind op) const noexcept {
    if (config_.observe_ops.empty()) {
        return is_default_activation(op);
    }
    return std::find(config_.observe_ops.begin(), config_.observe_ops.end(), op) !=
           config_.observe_ops.end();
}

PassResult CalibrationObserverPass::run(Graph& graph,
                                        std::span<const CalibrationSample> samples) const {
    PassResult result;
    std::vector<ProducerSnapshot> producers;
    producers.reserve(graph.nodes().size());
    for (const Node& node : graph.nodes()) {
        if (!observes(node.op)) {
            continue;
        }
        ProducerSnapshot snapshot;
        snapshot.id = node.id;
        snapshot.op = node.op;
        snapshot.name = node.name;
        snapshot.outputs = node.outputs;
        producers.push_back(std::move(snapshot));
    }

    for (const ProducerSnapshot& producer : producers) {
        for (const std::string& output : producer.outputs) {
            bool already_observed = false;
            for (const Node& node : graph.nodes()) {
                if (node.op == OpKind::Observer && node.inputs.size() == 1 &&
                    node.inputs.front() == output) {
                    already_observed = true;
                    break;
                }
            }
            if (already_observed) {
                continue;
            }

            ObserverConfig observer_config = config_.observer;
            auto observer = make_observer(observer_config);
            for (const CalibrationSample& sample : samples) {
                if (sample.tensor == output) {
                    observer->observe(sample.values);
                }
            }
            const QuantizationParams params = observer->finalize();
            const std::string observed_tensor = output + ".observer" +
                                                std::to_string(result.observers_inserted + 1);
            Node observer_node;
            observer_node.op = OpKind::Observer;
            observer_node.name = producer.name + ".observer";
            observer_node.inputs.push_back(output);
            observer_node.outputs.push_back(observed_tensor);
            observer_node.observer_kind = observer_config.kind;
            observer_node.observer_config = observer_config;
            observer_node.quantization = params;
            const NodeId observer_id = graph.insert_node_after(producer.id, std::move(observer_node));
            if (observer_id == 0) {
                continue;
            }
            ++result.observers_inserted;
            if (params.valid) {
                ++result.tensors_calibrated;
            }

            for (Node& node : graph.nodes()) {
                if (node.id == observer_id || node.id == producer.id) {
                    continue;
                }
                for (std::string& input : node.inputs) {
                    if (input == output) {
                        input = observed_tensor;
                    }
                }
            }

            if (config_.fold_into_quantize && params.valid) {
                for (Node& node : graph.nodes()) {
                    if (node.id == observer_id || node.op != OpKind::Quantize) {
                        continue;
                    }
                    const bool consumes_observed = std::any_of(
                        node.inputs.begin(), node.inputs.end(),
                        [&observed_tensor](const std::string& input) {
                            return input == observed_tensor;
                        });
                    if (consumes_observed) {
                        node.quantization = params;
                        node.scale_folded = true;
                        ++result.scales_folded;
                    }
                }
            }
        }
    }
    return result;
}

}  // namespace graph_quant_observer
