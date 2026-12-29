#include "test_support.hpp"

#include <array>
#include <barrier>
#include <numeric>
#include <thread>

int main() {
    constexpr std::size_t workers = 8;
    constexpr int rounds = 200;
    constexpr std::uint64_t page = 4096;
    constexpr auto cap = 127 * page;
    pin_mon::PinBudgetController controller({cap});
    controller.update(test::ram(96 * pin_mon::GiB));
    std::array<std::uint64_t, workers> held{};
    std::array<std::uint64_t, workers> rejected{};
    std::barrier<> phase(workers + 1);
    std::array<std::jthread, workers> pool;
    for (std::size_t id = 0; id < workers; ++id) {
        pool[id] = std::jthread([&, id] {
            for (int round = 0; round < rounds; ++round) {
                phase.arrive_and_wait();
                for (std::size_t i = 0; i < 64; ++i) {
                    const auto bytes = page * (i < 56 ? 1 + (i + id) % 7 : 1);
                    if (controller.try_reserve_pin(bytes)) {
                        held[id] += bytes;
                    } else {
                        ++rejected[id];
                    }
                }
                phase.arrive_and_wait();
                phase.arrive_and_wait();
                // Contend on both directions while some workers still hold their burst.
                test::check(controller.release_pin(held[id]));
                held[id] = 0;
                for (std::size_t i = 0; i < 64; ++i) {
                    const auto bytes = (1 + (i * 19 + id) % 64) * page;
                    if (controller.try_reserve_pin(bytes)) {
                        test::check(controller.snapshot().current_pinned <= cap);
                        test::check(controller.release_pin(bytes));
                    } else {
                        ++rejected[id];
                    }
                }
                phase.arrive_and_wait();
            }
        });
    }
    for (int round = 0; round < rounds; ++round) {
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        const auto full = controller.snapshot();
        const auto active = std::accumulate(held.begin(), held.end(), std::uint64_t{});
        test::check(full.current_pinned == active && active == cap && full.peak_pinned == cap);
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        const auto drained = controller.snapshot();
        test::check(drained.current_pinned == 0 && drained.peak_pinned == cap);
        test::check(drained.downgraded_bytes == 0);
        test::check(drained.rejected_attempts ==
                    std::accumulate(rejected.begin(), rejected.end(), std::uint64_t{}));
    }
}
