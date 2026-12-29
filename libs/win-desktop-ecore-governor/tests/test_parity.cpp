#include "check.hpp"
#include <ecore/governor.hpp>

#include <random>

using namespace std::chrono_literals;

int main() {
    // A reference countdown in physical cores, independent of the governor's
    // prefix offsets. Reuse the same deterministic generator for every run.
    std::mt19937 random(773);
    for (const std::size_t ecores : {0u, 2u, 8u, 12u, 80u}) {
        for (const std::size_t reserve : {0u, 4u, 12u}) {
            for (const std::size_t interval : {1u, 3u, 7u}) {
                const auto machine = ecore::Topology::synthetic(8, ecores, 2, 3);
                ecore::DesktopCoreGovernor gov(machine, {reserve, 12us, 6us, interval});
                const auto available = ecores > reserve ? ecores - reserve : 0;
                std::size_t parked = 0;
                auto remaining = interval;
                for (int i = 0; i < 4000; ++i) {
                    const auto value = static_cast<int>(random() % 18) - 1;
                    if (value > 12 && parked < available) {
                        ++parked;
                    }
                    if (value > 6 || value < 0 || parked == 0) {
                        remaining = interval;
                    } else if (--remaining == 0) {
                        --parked;
                        remaining = interval;
                    }
                    gov.report_jitter(std::chrono::microseconds(value));
                    const auto expected = 16 + 3 * (available - parked);
                    CHECK(gov.active_worker_count() == expected);
                    CHECK(gov.worker_active(expected - 1));
                    CHECK(!gov.worker_active(expected));
                }
            }
        }
    }
}
