// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <chrono>

int main() {
    bench::run_all([](bench::Workload& w) {
        using Clock = std::chrono::steady_clock;
        const auto run = [&] {
            if (!spec_verify::verify(w.batch)) std::exit(EXIT_FAILURE);
        };
        run();
        const auto start = Clock::now();
        run();
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        const int iterations = std::clamp(int(2000 / std::max(us, 1.0)), 1, 200);
        std::array<double, bench::groups> times{};
        for (auto& t : times) {
            const auto begin = Clock::now();
            for (int i = 0; i < iterations; ++i) run();
            t = std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / iterations;
        }
        w.report(times);
    });
}
