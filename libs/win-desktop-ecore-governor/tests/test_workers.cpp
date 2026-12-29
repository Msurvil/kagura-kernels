#include "check.hpp"
#include <ecore/governor.hpp>

#include <atomic>
#include <latch>
#include <thread>

using namespace std::chrono_literals;

int main() {
    ecore::DesktopCoreGovernor gov(ecore::Topology::synthetic(2, 6));
    gov.report_jitter(3ms);
    gov.report_jitter(3ms);
    CHECK(gov.wait_until_active(0));
    CHECK(gov.wait_until_active(1));

    std::latch ready(2);
    std::atomic<bool> recovered{false};
    std::thread first([&] {
        ready.count_down();
        CHECK(gov.wait_until_active(2));
        recovered.store(true);
        recovered.notify_one();
    });
    std::thread last([&] {
        ready.count_down();
        CHECK(!gov.wait_until_active(3));
    });
    ready.wait();
    gov.report_jitter(1ms);
    gov.report_jitter(1ms);
    CHECK(!recovered.load());
    gov.report_jitter(1ms);
    recovered.wait(false);
    CHECK(!gov.worker_active(3));
    gov.stop();
    first.join();
    last.join();
    CHECK(!gov.wait_until_active(0));
    gov.stop();

    // A sample racing shutdown cannot resurrect any workers.
    for (int i = 0; i < 64; ++i) {
        ecore::DesktopCoreGovernor race(ecore::Topology::synthetic(1, 5));
        std::thread probe([&] {
            for (int j = 0; j < 128; ++j) {
                race.report_jitter(3ms);
                race.report_jitter(0ms);
                race.report_jitter(0ms);
                race.report_jitter(0ms);
            }
        });
        race.stop();
        probe.join();
        CHECK(race.active_worker_count() == 0);
    }
}
