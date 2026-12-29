#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace {
std::atomic<std::uint64_t> allocations{0};
}

void* operator new(std::size_t size) {
  allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* ptr = std::malloc(size)) return ptr;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* ptr = std::malloc(size)) return ptr;
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
  prefill_stage_ring_arbiter::StageRing<4> ring;
  for (int i = 0; i < 4; ++i) {
    auto io = ring.try_acquire_io_slot();
    require_condition(io && ring.mark_io_done(*io), "noalloc warmup IO");
    auto h2d = ring.try_acquire_h2d_slot();
    require_condition(h2d && ring.mark_h2d_done(*h2d), "noalloc warmup H2D");
    auto compute = ring.try_acquire_compute_slot();
    require_condition(compute && ring.release_compute_slot(*compute), "noalloc warmup compute");
  }
  const auto before = allocations.load(std::memory_order_relaxed);
  for (int i = 0; i < 10000; ++i) {
    auto io = ring.try_acquire_io_slot();
    require_condition(io && ring.mark_io_done(*io), "noalloc IO");
    auto h2d = ring.try_acquire_h2d_slot();
    require_condition(h2d && ring.mark_h2d_done(*h2d), "noalloc H2D");
    auto compute = ring.try_acquire_compute_slot();
    require_condition(compute && ring.release_compute_slot(*compute), "noalloc compute");
  }
  require_condition(allocations.load(std::memory_order_relaxed) == before,
                    "hot path allocated memory");
  return 0;
}
