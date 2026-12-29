#include "tecm/metrics.hpp"
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstddef>
#include <new>
#include <vector>

namespace {
std::size_t allocations = 0;
}
void* operator new(std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
  assert(tecm::pass_at_k(10, 3, 1) == 0.3);
  assert(tecm::pass_at_k(7, 2, 1) == static_cast<double>(2) / 7.0);
  assert(tecm::pass_at_k(10, 3, 8) == 1.0);
  assert(tecm::pass_at_k(10, 0, 1) == 0.0);
  assert(tecm::pass_at_k(0, 0, 0) == 0.0);
  assert(tecm::pass_at_k(100000, 50000, 1000) > 0.999);
  const std::size_t before = allocations;
  (void)tecm::pass_at_k(1000, 100, 10);
  assert(allocations == before);
  const auto interval = tecm::wilson_interval(50, 100);
  assert(interval.lower > 0.4 && interval.upper < 0.6);
  const bool base[] = {true, false, false, true, false};
  const bool cand[] = {true, true, false, false, false};
  const auto m = tecm::mcnemar_test(base, cand, 5);
  assert(m.candidate_wins == 1 && m.baseline_wins == 1 && m.ties == 3);
  assert(m.p_value > 0.9);
  const std::vector<bool> vb{false, false, false, false, false, false, false, false, false, false};
  const std::vector<bool> vc{true, true, true, true, true, true, true, true, true, true};
  assert(tecm::mcnemar_test(vb, vc).significant);
}
