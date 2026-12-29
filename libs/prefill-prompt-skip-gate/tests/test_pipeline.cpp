#include "check.hpp"
#include "prompt_skip/estimate.hpp"
#include "prompt_skip/gate.hpp"
#include "prompt_skip/rows.hpp"

#include <array>

namespace ps = prompt_skip;

namespace test {
using State = std::array<float, 8>;

// A token-local update followed by a causal prefix sum over the full context.
State run(bool exact) {
    State state{1, 2, 3, 4, 5, 6, 7, 8};
    ps::Gate gate({2, 1, 0, 1, 2, 0.4, {1, 0, 0}, exact}, state.size());
    ps::Estimate sum{};
    for (std::size_t layer = 0; layer < 2; ++layer) {
        const auto plan = gate.route(state.size(), layer, {1, 0, state, {}, {}});
        sum += ps::estimate(plan.keep_mask, {{}, {2, 1}, 0});
        State scratch{};
        auto batch = std::span(scratch).first(plan.indices.size());
        ps::compact_rows<float>(plan.indices, 1, state, batch);
        for (float& x : batch) {
            x = x * 2 + 1;
        }
        ps::scatter_rows<float>(plan.indices, 1, batch, state);
    }
    CHECK(sum.dense.flops == 32);
    CHECK(sum.gated.flops == (exact ? 32 : 26));
    CHECK(state[0] == 7 && state[6] == 31 && state[7] == 35);
    CHECK(state[1] == (exact ? 11 : 5));
    for (std::size_t i = 1; i < state.size(); ++i) {
        state[i] += state[i - 1];
    }
    return state;
}
} // namespace test

int main() {
    test::State reference{1, 2, 3, 4, 5, 6, 7, 8};
    float prefix = 0;
    for (float& x : reference) {
        prefix += 4 * x + 3;
        x = prefix;
    }
    CHECK(::test::run(true) == reference);
    CHECK(::test::run(false).back() == reference.back() - (6 + 8 + 10));
}
