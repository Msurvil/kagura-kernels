#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <numeric>
#include <thread>

int main() {
    using pin_mon::GiB;
    using enum pin_mon::Tier;
    constexpr std::size_t workers = 6;
    constexpr int rounds = 300;
    constexpr auto chunk = GiB / 16;
    pin_mon::PinBudgetController controller;
    std::array<std::uint64_t, workers> held{};
    std::barrier<> phase(workers + 1);
    std::array<std::jthread, workers> pool;

    for (std::size_t id = 0; id < workers; ++id) {
        pool[id] = std::jthread([&, id] {
            for (int round = 0; round < rounds; ++round) {
                phase.arrive_and_wait();
                for (int j = 0; j < 128; ++j) {
                    if (controller.try_reserve_pin(chunk)) {
                        held[id] += chunk;
                    }
                }
                phase.arrive_and_wait();
                phase.arrive_and_wait();
                test::check(controller.release_pin(held[id]));
                held[id] = 0;
                phase.arrive_and_wait();
            }
        });
    }

    std::uint64_t reclaimed = 0;
    for (int round = 0; round < rounds; ++round) {
        controller.update(test::ram(96 * GiB));
        test::check(controller.try_reserve_pin(GiB));
        phase.arrive_and_wait();
        const bool hard = round % 2 == 0;
        const auto changed = controller.update(test::ram((hard ? 8 : 25) * GiB));
        phase.arrive_and_wait();
        const auto active = std::accumulate(held.begin(), held.end(), GiB);
        const auto settled = controller.snapshot();
        test::check(settled.current_pinned == active);
        // No releases raced the policy change. Every later admission must fit
        // the new cap. A hard stop must preserve the exact total at publication.
        test::check(changed.tier == (hard ? ColdStorage : PinnedLocked));
        test::check(changed.max_pin_bytes == (hard ? 0 : 13 * GiB));
        test::check(active == std::max(changed.current_pinned, changed.max_pin_bytes));
        test::check(!controller.try_reserve_pin(1));
        reclaimed += settled.bytes_to_downgrade();
        phase.arrive_and_wait();
        test::check(controller.release_pin(GiB));
        phase.arrive_and_wait();
        const auto drained = controller.snapshot();
        test::check(drained.current_pinned == 0 && drained.downgraded_bytes == reclaimed);
    }
}
