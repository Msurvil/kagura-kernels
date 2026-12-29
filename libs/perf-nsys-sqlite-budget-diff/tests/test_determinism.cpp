#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <vector>
using namespace perf_nsys;
int main() {
  std::vector<TraceEvent> events{{0, 0, 1, "kernel"}, {0, 1, 2, "HtoD"}, {1, 0, 4, "disk read"}};
  TraceCategorizer c;
  std::vector<RoundSummary> a, b;
  assert(c.summarize(events, a) && c.summarize(events, b));
  assert(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) assert(a[i].round == b[i].round && a[i].buckets == b[i].buckets);
  return 0;
}
