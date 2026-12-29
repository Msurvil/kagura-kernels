#include "perf_nsys/perf_nsys.hpp"
#include <chrono>
#include <iostream>
#include <vector>
using namespace perf_nsys;
int main() {
  constexpr std::size_t count = 240000;
  std::vector<TraceEvent> events; events.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const char* name = (i % 4 == 0) ? "kernel fused" : (i % 4 == 1) ? "HtoD memcpy" : (i % 4 == 2) ? "disk read" : "cpu task";
    events.push_back(TraceEvent{static_cast<std::uint32_t>(i / 1000), static_cast<double>(i), 0.01, name});
  }
  TraceCategorizer categorizer; std::vector<RoundSummary> summaries;
  const auto start = std::chrono::steady_clock::now();
  if (!categorizer.summarize(events, summaries)) return 2;
  std::vector<RoundDiff> diffs; BudgetDiffGate gate;
  if (!gate.compare(summaries, summaries, diffs)) return 3;
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << "events=" << count << " rounds=" << summaries.size() << " Mevents/sec=" << (static_cast<double>(count) / seconds / 1.0e6) << '\n';
  return 0;
}
