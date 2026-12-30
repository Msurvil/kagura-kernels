#include "graph_matmul_epilogue/matcher.hpp"

namespace graph_matmul_epilogue {
namespace {

[[nodiscard]] constexpr int stage_rank(OpCode opcode) noexcept {
    switch (opcode) {
    case OpCode::BiasAdd:
        return 1;
    case OpCode::Activation:
        return 2;
    case OpCode::ResidualAdd:
        return 3;
    case OpCode::Cast:
        return 4;
    default:
        return 0;
    }
}

[[nodiscard]] bool has_inputs(const Node& node, std::uint8_t count) noexcept {
    if (node.input_count != count) {
        return false;
    }
    for (std::uint8_t index = 0; index < count; ++index) {
        if (node.inputs[index] == invalid_node) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool PatternMatcher::try_match(const Graph& graph, NodeId output, Match& result) const noexcept {
    result = Match{};
    const Node* current = graph.find(output);
    if (current == nullptr) {
        return false;
    }

    Match candidate{};
    candidate.output = output;
    int previous_rank = 5;
    for (std::uint8_t step = 0; step < 5 && current != nullptr; ++step) {
        switch (current->opcode) {
        case OpCode::MatMul:
            if (current->input_count != 2 || current->inputs[0] == invalid_node ||
                current->inputs[1] == invalid_node || !graph.contains(current->inputs[0]) ||
                !graph.contains(current->inputs[1])) {
                return false;
            }
            candidate.matmul = current->id;
            candidate.valid = true;
            result = candidate;
            return true;

        case OpCode::BiasAdd:
            if (stage_rank(current->opcode) >= previous_rank || !has_inputs(*current, 2) ||
                !graph.contains(current->inputs[0]) || !graph.contains(current->inputs[1]) ||
                candidate.bias_add != invalid_node) {
                return false;
            }
            candidate.bias_add = current->id;
            candidate.bias_value = current->inputs[1];
            ++candidate.stage_count;
            previous_rank = stage_rank(current->opcode);
            current = graph.find(current->inputs[0]);
            break;

        case OpCode::Activation:
            if (stage_rank(current->opcode) >= previous_rank || !has_inputs(*current, 1) ||
                current->activation == ActivationKind::None || !graph.contains(current->inputs[0]) ||
                candidate.activation != invalid_node) {
                return false;
            }
            candidate.activation = current->id;
            candidate.activation_kind = current->activation;
            ++candidate.stage_count;
            previous_rank = stage_rank(current->opcode);
            current = graph.find(current->inputs[0]);
            break;

        case OpCode::ResidualAdd:
            if (stage_rank(current->opcode) >= previous_rank || !has_inputs(*current, 2) ||
                !graph.contains(current->inputs[0]) || !graph.contains(current->inputs[1]) ||
                candidate.residual_add != invalid_node) {
                return false;
            }
            candidate.residual_add = current->id;
            candidate.residual_value = current->inputs[1];
            ++candidate.stage_count;
            previous_rank = stage_rank(current->opcode);
            current = graph.find(current->inputs[0]);
            break;

        case OpCode::Cast:
            if (stage_rank(current->opcode) >= previous_rank || !has_inputs(*current, 1) ||
                current->cast_type == DataType::Unknown || !graph.contains(current->inputs[0]) ||
                candidate.cast != invalid_node) {
                return false;
            }
            candidate.cast = current->id;
            candidate.cast_type = current->cast_type;
            ++candidate.stage_count;
            previous_rank = stage_rank(current->opcode);
            current = graph.find(current->inputs[0]);
            break;

        default:
            return false;
        }
    }
    return false;
}

bool PatternMatcher::is_match(const Graph& graph, NodeId output) const noexcept {
    Match result{};
    return try_match(graph, output, result);
}

}  // namespace graph_matmul_epilogue
