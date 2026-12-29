#include "check.hpp"
#include "nvme/controller.hpp"

#include <limits>

using namespace nvme;

int main() {
    AdaptiveQdController controller;
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<double>::infinity();
    for (const double bad : {0.0, -1.0, nan, inf}) {
        CHECK(!controller.observe({bad, 1}) && !controller.observe({1, bad}));
        CHECK(controller.next() == Settings{} && !controller.settled());
    }

    // An apparent 0.5% gain at equal latency is inside the deadband.
    for (int i = 0; i < 15 && !controller.settled(); ++i) {
        const auto rate = controller.next() == Settings{} ? 6.0 : 6.03;
        CHECK(controller.observe({rate, 100}));
        CHECK(controller.best() == Settings{});
    }
    CHECK(controller.settled());
    unsigned probes = 0;
    for (int i = 0; i < 80; ++i) {
        if (controller.next() != controller.best()) ++probes;
        CHECK(controller.observe({i % 2 ? 5.94 : 6.06, i % 2 ? 95.0 : 105.0}));
        CHECK(controller.settled() && controller.best() == Settings{});
    }
    // The first noisy probe clears 1%, but its confirmation fails.
    CHECK(probes == 2 && controller.next() == controller.best());
    CHECK(controller.observe({2, 3000}) && controller.settled());
    CHECK(controller.observe({6, 100}) && controller.settled());
    CHECK(controller.observe({2, 3000}) && controller.settled());
    CHECK(controller.observe({2, 3000}) && !controller.settled());

    // A sustained tail reduction wins at equal throughput.
    for (int i = 0; i < 15 && !controller.settled(); ++i) {
        const auto latency = controller.next().split_bytes == 512 * kib ? 100.0 : 2000.0;
        CHECK(controller.observe({5.0, latency}));
    }
    CHECK(controller.settled() && controller.best().split_bytes == 512 * kib);
    // Slow drift is tracked by the EWMA, without restarting the search.
    for (int i = 1; i <= 50; ++i) {
        CHECK(controller.observe({5.0 + i * 0.05, 100}));
        CHECK(controller.settled());
    }
    controller.reset();
    CHECK(!controller.settled() && controller.next() == Settings{});
}
