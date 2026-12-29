#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
    ++allocations;
    return pointer;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
    ++allocations;
    return pointer;
  }
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
  const report_engine::Topology topology = report_engine::Topology::tree({2, 2}, {0.8, 0.7, 0.6});
  const std::size_t before = allocations.load();
  double total = 0.0;
  for (int iteration = 0; iteration < 100000; ++iteration) {
    total += topology.expected_accepted_tokens();
    total += topology.path_probability_sum();
  }
  const std::size_t after = allocations.load();
  require_true(total > 0.0, "hot path produced a result");
  require_true(before == after, "analytical hot path performs no heap allocations");
  return 0;
}
