#include "graph_matmul_epilogue/matcher.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace test_determinism {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_determinism: " << message << '\n';
        std::exit(1);
    }
}

std::uint32_t next_value(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

std::uint64_t signature(const graph_matmul_epilogue::Match& match) {
    std::uint64_t value = match.valid ? 1U : 0U;
    const graph_matmul_epilogue::NodeId fields[] = {
        match.output, match.matmul, match.bias_add, match.bias_value, match.activation,
        match.residual_add, match.residual_value, match.cast};
    for (auto field : fields) {
        value = (value * 1099511628211ULL) ^ field;
    }
    value = (value * 1099511628211ULL) ^ match.stage_count;
    value = (value * 1099511628211ULL) ^ static_cast<std::uint8_t>(match.activation_kind);
    value = (value * 1099511628211ULL) ^ static_cast<std::uint8_t>(match.cast_type);
    return value;
}

graph_matmul_epilogue::Graph make_graph() {
    using namespace graph_matmul_epilogue;
    Graph graph(256);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto residual_value = graph.add_input();
    std::uint32_t state = 0xA51CE55DU;
    NodeId current = graph.add_matmul(lhs, rhs);
    for (int index = 0; index < 48; ++index) {
        const auto choice = test_determinism::next_value(state) % 5U;
        if (choice == 0U) {
            current = graph.add_bias_add(current, bias_value);
        } else if (choice == 1U) {
            current = graph.add_activation(current, ActivationKind::Relu);
        } else if (choice == 2U) {
            current = graph.add_residual_add(current, residual_value);
        } else if (choice == 3U) {
            current = graph.add_cast(current, DataType::F16);
        } else {
            current = graph.add_matmul(current, rhs);
        }
    }
    return graph;
}

}  // namespace test_determinism

int main() {
    using namespace graph_matmul_epilogue;
    const Graph first = test_determinism::make_graph();
    const Graph second = test_determinism::make_graph();
    test_determinism::require(first.size() == second.size(), "deterministic graph sizes match");
    PatternMatcher matcher;
    std::uint64_t first_hash = 0;
    std::uint64_t second_hash = 0;
    std::size_t first_matches = 0;
    std::size_t second_matches = 0;
    for (NodeId id = 0; id < first.size(); ++id) {
        Match first_match{};
        Match second_match{};
        const bool first_valid = matcher.try_match(first, id, first_match);
        const bool second_valid = matcher.try_match(second, id, second_match);
        test_determinism::require(first_valid == second_valid, "match validity is deterministic");
        first_hash ^= test_determinism::signature(first_match) + id * 0x9E3779B97F4A7C15ULL;
        second_hash ^= test_determinism::signature(second_match) + id * 0x9E3779B97F4A7C15ULL;
        first_matches += first_valid ? 1U : 0U;
        second_matches += second_valid ? 1U : 0U;
    }
    test_determinism::require(first_hash == second_hash && first_matches == second_matches,
                              "match signatures are reproducible");
    test_determinism::require(first_matches > 0U, "generated graph contains matches");
    return 0;
}
