#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <thread>

int main() {
    using namespace std::chrono_literals;
    namespace prof = rdtscp_prof;
    const auto& clock = prof::clock_info();
    CHECK(std::isfinite(prof::tsc_ghz()) && prof::tsc_ghz() > 0);
    CHECK(clock.verification_error <= 0.005);
#ifndef RDTSCP_PROF_X64
    CHECK(!clock.uses_rdtscp);
#endif
    if (!clock.uses_rdtscp) {
        CHECK(prof::tsc_ghz() == 1.0);
    }
    auto previous = prof::read_cycles();
    for (int i = 0; i < 10000; ++i) {
        const auto next = prof::read_cycles();
        CHECK(next >= previous);
        previous = next;
    }

    prof::CycleProfiler<1> profiler;
    const auto id = profiler.add_bucket("sleep");
    std::array<double, 5> errors{};
    for (auto& error : errors) {
        profiler.reset();
        const auto begin = std::chrono::steady_clock::now();
        {
            const auto scope = profiler.scope(id);
            std::this_thread::sleep_for(12ms);
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(end - begin).count();
        const auto row = profiler.row(id);
        CHECK(row.count == 1);
        CHECK(row.total_ms > 0 && row.mean_us == row.max_us);
        error = std::abs(row.total_ms / elapsed - 1.0);
    }
    std::sort(errors.begin(), errors.end());
    std::printf("native=%d GHz=%.8f median error=%.8f\n",
                clock.uses_rdtscp, prof::tsc_ghz(), errors[2]);
    CHECK(errors[2] < 0.01);
}
