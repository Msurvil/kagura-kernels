// SPDX-License-Identifier: MIT
#pragma once

#include "doorbell/doorbell.hpp"

#include <chrono>
#include <iostream>

namespace bench {
using Clock = std::chrono::steady_clock;

inline std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

inline void print_summary(const char* label, const doorbell::LatencySummary& s) {
    std::cout << label << " (ns)  n=" << s.count << "  P50=" << s.p50_ns
              << "  P95=" << s.p95_ns << "  P99=" << s.p99_ns << "  max=" << s.max_ns << '\n';
}

inline void report(const doorbell::LatencyHistogram& round_trips,
                   const doorbell::AdaptiveWaiter& waiter) {
    const auto d = waiter.diagnostics();
    print_summary("Round trip", round_trips.summary());
    print_summary("Wait only ", d.latency);
    std::cout << "WAITPKG=" << (waiter.uses_waitpkg() ? "on" : "off")
              << "  stage hits=" << d.stage1_hits << '/' << d.stage2_hits << '/'
              << d.stage3_hits << '/' << d.stage4_hits << "  probes=" << d.probes
              << "  blocks=" << d.blocks << "  timeouts=" << d.timeouts
              << "  errors=" << d.errors << '\n';
}
} // namespace bench
