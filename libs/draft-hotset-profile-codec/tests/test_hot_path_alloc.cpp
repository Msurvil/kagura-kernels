#include "hsp/hotset_profile.hpp"
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> monitor{false};
std::atomic<std::size_t> allocations{0};
}
void* operator new(std::size_t size) {
  if (monitor.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  if (monitor.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
  hsp::HotsetProfile p(4, 8, 1000.0, 1000000);
  monitor.store(true, std::memory_order_relaxed);
  for (int i = 0; i < 10000; ++i) p.update(static_cast<std::size_t>(i) % 4, static_cast<std::size_t>(i) % 8, 0.5);
  monitor.store(false, std::memory_order_relaxed);
  assert(allocations.load(std::memory_order_relaxed) == 0);
  return 0;
}
