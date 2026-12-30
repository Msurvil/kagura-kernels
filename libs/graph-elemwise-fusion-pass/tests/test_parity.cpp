#include "check.hpp"

#include <array>
#include <bit>
#include <numeric>
#include <random>

namespace test {

using Lanes = std::array<double, 5>;
using Inputs = std::vector<std::vector<gef::Id>>;

template<class Load>
double evaluate(gef::Id v, std::size_t lane, const Inputs& inputs, Load load) {
    double x = static_cast<double>(v + lane) - 17.0;
    for (auto p : inputs[v]) x = (x - load(p)) * 0.5;
    return v % 2 ? x : (std::max)(x, 0.0);
}

void compare_values(const gef::Plan& plan, const std::vector<gef::Id>& reference,
                    const Inputs& inputs) {
    std::vector<Lanes> expected(reference.size()), buffers(reference.size());
    std::vector<double> local(reference.size());
    for (auto v : reference) {
        for (std::size_t lane = 0; lane < Lanes{}.size(); ++lane)
            expected[v][lane] = test::evaluate(v, lane, inputs,
                [&](gef::Id p) { return expected[p][lane]; });
    }
    for (gef::Id g = 0; g < plan.group_count(); ++g) {
        for (std::size_t lane = 0; lane < Lanes{}.size(); ++lane) {
            for (auto v : plan.members(g)) {
                local[v] = test::evaluate(v, lane, inputs, [&](gef::Id p) {
                    if (plan.group_of[p] == g) return local[p];
                    CHECK(plan.last_use[p] != gef::none && plan.last_use[p] >= g);
                    return buffers[p][lane];
                });
                CHECK(std::bit_cast<std::uint64_t>(local[v]) ==
                      std::bit_cast<std::uint64_t>(expected[v][lane]));
                if (plan.last_use[v] != gef::none) buffers[v][lane] = local[v];
            }
        }
    }
}

} // namespace test

int main() {
    using namespace gef;
    std::mt19937 rng(7531);
    Planner first(96, 384), second(96, 384);
    for (Id round = 0; round < 250; ++round) {
        const Id n = 1 + rng() % 96;
        std::vector<Id> reference(n);
        std::iota(reference.begin(), reference.end(), 0u);
        std::shuffle(reference.begin(), reference.end(), rng);
        std::vector<Node> nodes(n);
        std::vector<Edge> edges;
        test::Inputs inputs(n);
        for (Id i = 0; i < n; ++i) {
            const Id v = reference[i];
            nodes[v].kind = i < 3 ? Kind::input :
                            (rng() % 9 ? Kind::elementwise : Kind::barrier);
            nodes[v].domain = rng() % 5 == 0;
            nodes[v].output = rng() % 13 == 0;
            if (i < 3) continue;
            for (Id k = 1 + rng() % 4; k; --k) {
                const Id u = reference[rng() % i];
                edges.push_back({u, v});
                inputs[v].push_back(u);
            }
        }
        const Options options{1 + round % 16, round % 5 != 0, round % 7 != 0};
        const auto a = first.plan(nodes, edges, options);
        test::verify(a, nodes, edges, options);
        test::compare_values(a, reference, inputs);
        std::shuffle(edges.begin(), edges.end(), rng);
        const auto b = second.plan(nodes, edges, options);
        test::verify(b, nodes, edges, options);
        CHECK(std::ranges::equal(a.order, b.order));
        CHECK(std::ranges::equal(a.offsets, b.offsets));
        CHECK(std::ranges::equal(a.idom, b.idom));
        CHECK(std::ranges::equal(a.ipdom, b.ipdom));
        CHECK(std::ranges::equal(a.last_use, b.last_use));
        CHECK(a.horizontal_merges == b.horizontal_merges);
    }
    return 0;
}
