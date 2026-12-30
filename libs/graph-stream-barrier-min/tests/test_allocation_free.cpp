#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace {

std::atomic<std::size_t> allocation_count{0};

void* allocate_bytes(std::size_t size) {
  if (size == 0) {
    size = 1;
  }
  void* pointer = std::malloc(size);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  return pointer;
}

}  // namespace

void* operator new(std::size_t size) { return allocate_bytes(size); }
void* operator new[](std::size_t size) { return allocate_bytes(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::PlanStatus;
  using graph_stream_barrier_min::Workspace;

  Dag graph;
  for (int index = 0; index < 24; ++index) {
    graph.add_operation("node");
  }
  for (std::uint32_t from = 0; from < 24; ++from) {
    for (std::uint32_t to = from + 1; to < 24; ++to) {
      if ((from * 13U + to * 3U) % 7U < 2U) {
        graph.add_dependency(from, to);
      }
    }
  }
  Workspace workspace;
  workspace.reserve(graph.operation_count(), 3);
  Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 3;
  test_support::expect_equal(BarrierMinimizer{}.plan(graph, options, workspace, plan),
                             PlanStatus::ok, "warm-up plan succeeds");
  allocation_count.store(0, std::memory_order_relaxed);
  for (int iteration = 0; iteration < 6; ++iteration) {
    test_support::expect_equal(BarrierMinimizer{}.plan(graph, options, workspace, plan),
                               PlanStatus::ok, "reused plan succeeds");
  }
  test_support::expect_equal(allocation_count.load(std::memory_order_relaxed),
                             std::size_t{0}, "hot path has no heap allocations");
  return 0;
}
