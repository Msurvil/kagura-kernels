#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <vector>
using namespace perf_nsys;
int main() {
  TraceCategorizer c;
  std::vector<TraceEvent> events;
  for (unsigned i = 0; i < 100; ++i) events.push_back(TraceEvent{7, static_cast<double>(i), 0.25, i % 2 ? "kernel" : "cpu"});
  std::vector<RoundSummary> rows;
  assert(c.summarize(events, rows) && rows.size() == 1);
  assert(rows[0].accounting_ok(1e-12));
  assert(rows[0].total_round_ms == 25.0);
  return 0;
}
