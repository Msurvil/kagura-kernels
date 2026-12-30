#include "test.hpp"

#include <algorithm>

int main() {
    using gg::Op;
    std::uint32_t state = 0x45d08ac1u;
    const auto draw = [&]() { return (state = 1664525u * state + 1013904223u) >> 8; };
    constexpr gg::Id width = 37;
    std::array<float, 3 * width> inputs{};
    // Integer-valued lanes keep every operation exact, including contractions.
    for (int trial = 0; trial < 128; ++trial) {
        gg::Graph graph{3, {}, {26, 16, 8}};
        std::array<std::array<float, width>, 27> oracle{};
        for (gg::Id i = 0; i < inputs.size(); ++i)
            oracle[i / width][i % width] = inputs[i] = static_cast<float>(draw() % 3) - 1;
        for (gg::Id i = 3; i < oracle.size(); ++i) {
            constexpr Op choices[]{Op::add, Op::sub, Op::mul, Op::relu};
            const Op op = choices[draw() % 4];
            const gg::Id a = i - 1, b = draw() % (op == Op::mul ? 3 : i);
            graph.nodes.push_back({op, {a, b}});
            for (gg::Id j = 0; j < width; ++j) {
                const float x = oracle[a][j], y = oracle[b][j];
                if (op == Op::mul) oracle[i][j] = x * y;
                if (op == Op::add) oracle[i][j] = x + y;
                if (op == Op::sub) oracle[i][j] = x - y;
                if (op == Op::relu) oracle[i][j] = std::max(0.0f, x);
            }
        }
        const gg::Program reference(graph), fused(graph, gg::Fusion::enabled);
        std::vector<float> work(gg::workspace_size(reference, fused, width));
        gg::Report reports[3]{};
        for (float sentinel : {-17.0f, 42.0f}) {
            std::ranges::fill(work, sentinel);
            CHECK(gg::check(reference, fused, width, inputs, work, reports));
            const auto result = fused.evaluate(width, inputs, work);
            for (gg::Id i = 0; i < result.size(); ++i)
                CHECK(std::ranges::equal(result[i], oracle[graph.outputs[i]]));
        }
    }
    return 0;
}
