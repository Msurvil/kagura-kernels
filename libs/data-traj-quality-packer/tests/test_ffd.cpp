#include "support.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace tp = traj_packer;

namespace reference {

std::vector<tp::Placement> first_fit(std::span<const std::uint32_t> lengths,
                                     std::uint32_t context) {
    std::vector<std::size_t> order(lengths.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [lengths](auto i, auto j) {
        return lengths[i] > lengths[j];
    });
    std::vector<std::uint32_t> used;
    std::vector<std::vector<tp::Placement>> bins;
    for (auto index : order) {
        std::size_t bin = 0;
        while (bin < used.size() && used[bin] + lengths[index] > context) ++bin;
        if (bin == used.size()) {
            used.push_back(0);
            bins.emplace_back();
        }
        bins[bin].push_back({index, bin, used[bin]});
        used[bin] += lengths[index];
    }
    std::vector<tp::Placement> result;
    for (const auto& bin : bins) result.insert(result.end(), bin.begin(), bin.end());
    return result;
}

} // namespace reference

int main() {
    std::mt19937 random(7341);
    for (const auto context : {4096u, 8192u, 16384u, 32768u}) {
        tp::FfdPlanner planner(context, 257);
        CHECK(planner.plan({}).empty());
        const std::array lengths{context / 2, context / 2, context, context / 2, context / 2};
        const std::array<tp::Placement, 5> known{{
            {2, 0, 0}, {0, 1, 0}, {1, 1, context / 2}, {3, 2, 0}, {4, 2, context / 2}
        }};
        CHECK(std::ranges::equal(planner.plan(lengths), known));
        for (std::size_t n = 1; n <= 257; ++n) {
            std::vector<std::uint32_t> input(n);
            for (auto& value : input) {
                const auto draw = static_cast<std::uint32_t>(random());
                value = n % 2 == 0 ? 1 + draw % context : (1 + draw % 8) * (context / 8);
            }
            const auto expected = reference::first_fit(input, context);
            CHECK(std::ranges::equal(planner.plan(input), expected));
            CHECK(std::ranges::equal(planner.plan(input), expected));
        }
    }
    tp::FfdPlanner planner(4096, 1);
    checks::throws<std::invalid_argument>([&] { (void)planner.plan(std::array{0u}); });
    checks::throws<std::invalid_argument>([&] { (void)planner.plan(std::array{4097u}); });
    checks::throws<std::length_error>([&] { (void)planner.plan(std::array{1u, 1u}); });
    CHECK(planner.plan(std::array{4096u}).front() == tp::Placement{0, 0, 0});
    return 0;
}
