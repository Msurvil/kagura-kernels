#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}
void* operator new(std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
  perf_nsys::TraceCategorizer categorizer;
  const std::string_view names[] = {"kernel", "HtoD", "DtoH", "disk read", "cpu", "barrier", "graph launch", "idle gap"};
  allocations = 0;
  for (int repeat = 0; repeat < 10000; ++repeat)
    for (std::string_view name : names) {
      (void)categorizer.classify(name);
      (void)categorizer.forbidden(name);
    }
  assert(allocations == 0);
  return 0;
}
