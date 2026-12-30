#include "check.hpp"

#include <algorithm>
#include <numeric>
#include <random>

int main() {
    // Evaluate a seeded scalar DAG both as built and after permuting its storage.
    constexpr std::size_t count = 2048;
    ir::Graph graph;
    std::vector<float> reference{-1, 1, 2};
    for (std::size_t i = 0; i < reference.size(); ++i) graph.input({ir::DType::f32});
    std::mt19937 random(81723);
    for (std::size_t i = reference.size(); i < count; ++i) {
        const ir::Value a{random() % i}, b{random() % i};
        if (i % 3 == 0) {
            graph.add(a, b);
            reference.push_back(reference[a.id] + reference[b.id]);
        } else if (i % 3 == 1) {
            graph.mul(a, {0});
            reference.push_back(-reference[a.id]);
        } else {
            graph.relu(a);
            reference.push_back(std::max(reference[a.id], 0.0f));
        }
        graph.output({i});
    }
    ir::verify(graph.view());

    std::vector<std::size_t> slots(count);
    std::iota(slots.begin(), slots.end(), std::size_t{0});
    for (std::size_t i = count - 1; i > 3; --i) std::swap(slots[i], slots[3 + random() % (i - 2)]);
    const auto remap = [&](ir::Value v) { return v == ir::Value{} ? v : ir::Value{slots[v.id]}; };
    std::vector<ir::Node> permuted(count, graph.at({0}));
    std::vector<ir::Value> outputs;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& n = graph.at({i});
        permuted[slots[i]] = {n.op, n.type, remap(n.lhs), remap(n.rhs)};
    }
    for (auto v : graph.view().outputs) outputs.push_back(remap(v));

    const ir::GraphView view{permuted, outputs};
    ir::Workspace work;
    const auto order = work.topological_sort(view);
    CHECK(order.size() == count);
    std::vector<bool> seen(count);
    std::vector<float> values(count);
    for (auto v : order) {
        CHECK(v.id < count && !seen[v.id]);
        const auto& n = permuted[v.id];
        CHECK(n.lhs == ir::Value{} || seen[n.lhs.id]);
        CHECK(n.rhs == ir::Value{} || seen[n.rhs.id]);
        switch (n.op) {
        case ir::Op::input: values[v.id] = reference[v.id]; break;
        case ir::Op::add: values[v.id] = values[n.lhs.id] + values[n.rhs.id]; break;
        case ir::Op::mul: values[v.id] = values[n.lhs.id] * values[n.rhs.id]; break;
        case ir::Op::relu: values[v.id] = std::max(0.0f, values[n.lhs.id]); break;
        default: CHECK(false);
        }
        seen[v.id] = true;
    }
    for (std::size_t i = 0; i < count; ++i) CHECK(reference[i] == values[slots[i]]);
    CHECK(ir::serialize(view) == ir::serialize(graph.view()));
    return 0;
}
