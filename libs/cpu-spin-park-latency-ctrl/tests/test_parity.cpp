#include "check.hpp"
#include "spin_park/controller.hpp"

#include <array>
#include <cmath>
#include <utility>

namespace {
using Row = std::array<double, 1009>;

double step(const Row& row, std::size_t i) {
    const auto left = (i + row.size() - 1) % row.size();
    const auto right = (i + 1) % row.size();
    return 0.5 * row[i] + 0.25 * (row[left] + row[right]);
}
} // namespace

int main() {
    // Each layer reads the previous layer across worker boundaries.
    Row initial{};
    for (std::size_t i = 0; i < initial.size(); ++i) {
        initial[i] = static_cast<double>((i * 121) % 997) / 997;
    }
    for (const auto config : {spin_park::SpinConfig{0, 0}, spin_park::SpinConfig{},
                              spin_park::SpinConfig{100, 100, 1, true}}) {
        spin_park::AdaptiveSpinParkController pool(4, config);
        Row serial = initial, parallel = initial, next_serial{}, next_parallel{};
        for (int layer = 0; layer < 128; ++layer) {
            pool.dispatch_and_wait(initial.size(), [&](std::size_t i) {
                next_parallel[i] = ::step(parallel, i);
            });
            for (std::size_t i = 0; i < initial.size(); ++i) {
                next_serial[i] = ::step(serial, i);
                CHECK(std::abs(next_parallel[i] - next_serial[i]) <= 1e-14);
            }
            std::swap(parallel, next_parallel);
            std::swap(serial, next_serial);
            if (layer % 8 == 7) {
                pool.end_round();
            }
        }
    }
}
