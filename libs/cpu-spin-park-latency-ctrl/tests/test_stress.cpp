#include "check.hpp"
#include "spin_park/controller.hpp"

#include <array>
#include <atomic>
#include <string_view>

namespace {
template<std::size_t workers>
void exercise() {
    constexpr unsigned cycles = 55001;
    spin_park::AdaptiveSpinParkController pool(workers);
    std::array<std::atomic<unsigned>, workers> epochs{};
    unsigned generation = 0;
    const auto dispatch = [&] {
        ++generation;
        pool.dispatch_and_wait(workers, [&](std::size_t i) {
            CHECK(epochs[i].exchange(generation, std::memory_order_relaxed) == generation - 1);
        });
        for (const auto& observed : epochs) {
            CHECK(observed.load(std::memory_order_relaxed) == generation);
        }
    };

    dispatch();
    for (unsigned cycle = 1; cycle <= cycles; ++cycle) {
        dispatch();
        pool.end_round();
        CHECK(pool.spin_budget_us() == 0);
        if (cycle % 11 != 0) {
            // 50,001 times, require all workers to reach the parking protocol.
            CHECK(test::eventually([&] { return pool.parked_workers() == workers; }));
        }
        // The other 5,000 iterations race publication with the idle indication.
        dispatch();
    }
    pool.end_round();
    CHECK(test::eventually([&] { return pool.parked_workers() == workers; }));
    std::printf("%zu workers, %u burst/idle/burst cycles, %u dispatches, %zu callbacks\n",
                workers, cycles, generation, workers * generation);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        ::exercise<4>();
    } else {
        CHECK(argc == 2 && std::string_view(argv[1]) == "8");
        ::exercise<8>();
    }
}
