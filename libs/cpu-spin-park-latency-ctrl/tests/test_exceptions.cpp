#include "check.hpp"
#include "spin_park/controller.hpp"

#include <atomic>
#include <stdexcept>

int main() {
    spin_park::AdaptiveSpinParkController pool(4);
    std::atomic<int> finished{};
    struct Failure {};
    for (int i = 0; i < 64; ++i) {
        CHECK(test::throws<Failure>([&] {
            pool.dispatch_and_wait(4, [&](std::size_t index) {
                if (index != 0) {
                    throw Failure{};
                }
                ++finished;
            });
        }));
        CHECK(finished.load() == i + 1);
        pool.end_round();
    }
    CHECK(test::throws<std::logic_error>([&] {
        pool.dispatch_and_wait(1, [&](std::size_t) {
            pool.dispatch_and_wait(1, [](std::size_t) {});
        });
    }));
    pool.dispatch_and_wait(17, [&](std::size_t) { ++finished; });
    CHECK(finished.load() == 81);
}
