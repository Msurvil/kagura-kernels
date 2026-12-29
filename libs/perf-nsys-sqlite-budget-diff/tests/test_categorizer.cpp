#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <cmath>
#include <vector>
using namespace perf_nsys;
int main() {
  TraceCategorizer c;
  assert(c.classify("my_kernel_v2") == Bucket::ComputeKernel);
  assert(c.classify("[CUDA memcpy HtoD]") == Bucket::HostToDevice);
  assert(c.classify("memcpy DtoH") == Bucket::DeviceToHost);
  assert(c.classify("nvme file read") == Bucket::StorageIo);
  assert(c.classify("cudaDeviceSynchronize") == Bucket::SyncBarrier);
  assert(c.classify("CUDA Graph Launch") == Bucket::GraphLaunch);
  assert(c.classify("idle gap") == Bucket::IdleGap);
  assert(c.forbidden("graph instantiate") == ForbiddenKind::GraphReinstantiation);
  assert(c.forbidden("device-wide sync") == ForbiddenKind::DeviceWideSync);
  assert(c.forbidden("fallback kernel") == ForbiddenKind::FallbackKernel);
  std::vector<TraceEvent> events{{1, 0, 2, "kernel"}, {1, 2, 1, "HtoD"}, {1, 3, 4, "cpu task"}};
  std::vector<RoundSummary> rows;
  assert(c.summarize(events, rows));
  assert(rows.size() == 1 && rows[0].accounting_ok());
  assert(std::abs(rows[0].total_round_ms - 7.0) < 1e-12);
  return 0;
}
