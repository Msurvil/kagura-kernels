#include "tier_m5/union_prefetch.hpp"

#include <cassert>
#include <cstdlib>
#include <new>

namespace {
bool track_allocations = false;
std::size_t allocation_count = 0;
}

void* operator new(std::size_t size) {
  if (track_allocations) {
    ++allocation_count;
  }
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
    return ptr;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
  using namespace tier_m5;
  TransitionModel model(16, 4);
  for (std::uint32_t current = 0; current < 16; ++current) {
    const TransitionEntry row[] = {{static_cast<std::uint32_t>((current + 1) % 16), 0.6F},
                                   {static_cast<std::uint32_t>((current + 2) % 16), 0.4F}};
    assert(model.set_row(current, PredictionHorizon::one_step, row));
  }
  UnionPrefetchScheduler scheduler(16, 5);
  const RoutingChoice choices[] = {{0, 0.5F}, {1, 0.5F}};
  const TokenRouting tokens[] = {choices, choices, choices, choices, choices};
  const ExpertSpec specs[16] = {};
  ExpertSpec mutable_specs[16] = {};
  for (auto& spec : mutable_specs) {
    spec.size_bytes = 32;
    spec.weight_factor = 1.0F;
  }
  allocation_count = 0;
  track_allocations = true;
  const ScheduleResult result = scheduler.schedule(model, tokens, {}, mutable_specs, 1024);
  track_allocations = false;
  (void)specs;
  assert(result.success());
  assert(allocation_count == 0);
  return 0;
}
