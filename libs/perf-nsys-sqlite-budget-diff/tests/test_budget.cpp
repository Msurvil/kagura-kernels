#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <string>
#include <vector>
using namespace perf_nsys;
int main() {
  RoundSummary before; before.round = 3; before.buckets[0] = 10; before.total_round_ms = 10;
  RoundSummary after = before; after.buckets[0] = 10.2; after.total_round_ms = 10.2;
  BudgetDiffGate gate;
  std::vector<RoundDiff> diffs;
  std::string error;
  assert(gate.compare(std::span{&before, 1}, std::span{&after, 1}, diffs, &error));
  assert(diffs.size() == 1 && diffs[0].pass);
  assert(gate.markdown(diffs).find("BEFORE -> AFTER") != std::string::npos);
  assert(gate.json(diffs).find("\"round\":3") != std::string::npos);
  after.buckets[0] = 11; after.total_round_ms = 11;
  assert(!gate.compare(std::span{&before, 1}, std::span{&after, 1}, diffs, &error));
  assert(!diffs[0].pass);
  after = before; after.forbidden = ForbiddenKind::FallbackKernel;
  assert(!gate.compare(std::span{&before, 1}, std::span{&after, 1}, diffs, &error));
  assert(!diffs[0].pass);
  return 0;
}
