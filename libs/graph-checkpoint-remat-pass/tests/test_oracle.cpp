#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <random>
#include <tuple>

namespace test {
using Key = std::tuple<remat::Amount, std::size_t, remat::Amount, unsigned>;

// Independent depth-first interpreter, memoized for just one backward request group.
void visit(remat::Graph graph, remat::Id id, unsigned& seen, remat::Amount& work) {
    const unsigned bit = 1u << id;
    if ((seen & bit) == 0) {
        seen |= bit;
        work += graph.forward[id].cost;
        for (auto parent : graph.forward[id].inputs) {
            test::visit(graph, parent, seen, work);
        }
    }
}

Key score(remat::Graph graph, unsigned saved) {
    remat::Amount bytes = 0, work = 0;
    std::size_t count = 0;
    for (remat::Id i = 0; i < graph.forward.size(); ++i) {
        if (saved & (1u << i)) {
            bytes += graph.forward[i].bytes;
        }
    }
    for (auto step : graph.backward) {
        unsigned seen = saved;
        for (auto id : step.needs) {
            test::visit(graph, id, seen, work);
        }
        count += static_cast<std::size_t>(std::popcount(seen ^ saved));
    }
    return {work, count, bytes, saved};
}

void verify(remat::Planner& planner, remat::Graph graph,
            const remat::Selection& plan, unsigned saved) {
    using namespace remat;
    std::array<Instruction, 45> code{};
    std::array<Value, 135> args{};
    std::array<Id, 45> last{};
    const auto output = planner.emit(code, args);
    CHECK(output.written && !output.peak_overflow);
    Id pc = 0, cursor = 0;
    for (Id b = 0; b < graph.backward.size(); ++b) {
        unsigned needed = saved;
        Amount work = 0;
        for (Id id : graph.backward[b].needs) {
            test::visit(graph, id, needed, work);
        }
        std::array<Id, 8> producer{};
        const auto inspect = [&](Code action, Id original, Ids inputs) {
            const auto& inst = code.at(pc);
            CHECK(inst.code == action && inst.original == original);
            CHECK(inst.first_operand == cursor && inst.operand_count == inputs.size());
            last[pc] = pc;
            for (Id input : inputs) {
                const auto arg = args.at(cursor++);
                if (saved & (1u << input)) {
                    CHECK(arg == Value{Source::forward, input});
                } else {
                    CHECK(arg == Value{Source::replay, producer[input]});
                    last[arg.index] = pc;
                }
            }
            ++pc;
        };
        for (Id id = 0; id < graph.forward.size(); ++id) {
            if ((needed ^ saved) & (1u << id)) {
                producer[id] = pc;
                inspect(Code::replay, id, graph.forward[id].inputs);
            }
        }
        inspect(Code::backward, b, graph.backward[b].needs);
    }
    CHECK(pc == plan.instruction_count && cursor == plan.operand_count);
    Amount peak = 0;
    for (Id i = 0; i < pc; ++i) {
        CHECK(code[i].last_use == last[i]);
        Amount live = 0;
        for (Id j = 0; j <= i; ++j) {
            if (code[j].code == Code::replay && i <= last[j]) {
                live += graph.forward[code[j].original].bytes;
            }
        }
        peak = std::max(peak, live);
    }
    CHECK(peak == output.peak_replay_bytes);
}
}  // namespace test

int main() {
    using namespace remat;
    std::mt19937 rng(19317);
    for (int sample = 0; sample < 64; ++sample) {
        Node nodes[8]{};
        Backward steps[5]{};
        std::array<Id, 3> edges[8]{}, requests[5]{};
        for (Id i = 0; i < 8; ++i) {
            for (auto& arg : edges[i]) {
                arg = i == 0 ? 0 : rng() % i;
            }
            nodes[i] = {std::span(edges[i]).first(i == 0 ? 0 : rng() % 4),
                        1 + rng() % 7, rng() % 11};
        }
        for (Id i = 0; i < 5; ++i) {
            for (auto& arg : requests[i]) {
                arg = rng() % 8;
            }
            steps[i].needs = std::span(requests[i]).first(rng() % 4);
        }
        const Graph graph{nodes, steps};
        Planner planner(graph);
        std::array<test::Key, 256> all{};
        for (unsigned mask = 0; mask < all.size(); ++mask) {
            all[mask] = test::score(graph, mask);
        }
        for (Amount budget = 0; budget <= 32; ++budget) {
            auto best = all[0];
            for (const auto& key : all) {
                if (std::get<2>(key) <= budget && key < best) {
                    best = key;
                }
            }
            for (std::size_t limit : {0u, 8u}) {
                const auto plan = planner.select(budget, limit);
                CHECK(plan.feasible && plan.saved_bytes <= budget);
                unsigned mask = 0;
                for (auto id : plan.checkpoints) {
                    mask |= 1u << id;
                }
                const test::Key actual{plan.replay_cost, plan.instruction_count - 5,
                                       plan.saved_bytes, mask};
                CHECK(actual == all[mask]);
                CHECK(limit == 0 || plan.optimal);
                CHECK(!plan.optimal || actual == best);
                test::verify(planner, graph, plan, mask);
            }
        }
    }
    return 0;
}
