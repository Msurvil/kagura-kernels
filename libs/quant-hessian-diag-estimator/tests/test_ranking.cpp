#include "check.hpp"
#include "qhess/allocation.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

int main() {
    std::array<qhess::Expert, 5> input{{
        {8, 7, {32, {5, 4, 2, 0}}},
        {3, 9, {8, {5, 3, 1, 0.125}}},
        {8, 1, {32, {5, 3, 2, 1}}},
        {3, 2, {16, {6, 1, 0, 0}}},
        {1, 9, {48, {10, 2, 1, 1}}}
    }};
    const qhess::AllocationTable table(input);
    const auto layers = table.layers();
    const auto experts = table.experts();
    test::check(layers.size() == 3 && experts.size() == 5);
    test::check(layers[0].layer == 3 && layers[1].layer == 1 && layers[2].layer == 8);
    test::check(layers[0].sensitivity.weight_count == 24);
    test::check(layers[0].sensitivity.error == qhess::ErrorCurve{11, 4, 1, 0.125});
    test::check(layers[2].sensitivity.error == qhess::ErrorCurve{10, 7, 4, 1});
    test::check(experts[0].layer == 1 && experts[0].expert_id == 9);
    test::check(experts[1].layer == 3 && experts[1].expert_id == 2);
    test::check(experts[2].layer == 3 && experts[2].expert_id == 9);
    test::check(experts[3].layer == 8 && experts[3].expert_id == 1);
    test::check(experts[4].layer == 8 && experts[4].expert_id == 7);
    std::reverse(input.begin(), input.end());
    const qhess::AllocationTable reordered(input);
    test::check(reordered.json() == table.json());
    test::check(reordered.csv() == table.csv());

    input[1] = input[0];
    test::throws<std::invalid_argument>([&] { (void)qhess::AllocationTable(input); });
    std::array<qhess::Expert, 2> overflow{{
        {1, 0, {std::numeric_limits<std::uint64_t>::max(), {}}},
        {1, 1, {1, {}}}
    }};
    test::throws<std::overflow_error>([&] { (void)qhess::AllocationTable(overflow); });
    for (auto& expert : overflow) {
        expert.sensitivity = {16, {std::numeric_limits<double>::max(), 0, 0, 0}};
    }
    test::throws<std::overflow_error>([&] { (void)qhess::AllocationTable(overflow); });
}
