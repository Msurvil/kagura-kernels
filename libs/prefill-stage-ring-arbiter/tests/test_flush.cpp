#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

#include <atomic>
#include <chrono>
#include <thread>

int main() {
  prefill_stage_ring_arbiter::StageRing<2> ring;
  auto a = ring.try_acquire_io_slot();
  auto b = ring.try_acquire_io_slot();
  require_condition(a && b, "fill ring before flush");
  std::atomic<bool> returned{false};
  std::atomic<bool> empty{false};
  std::thread waiter([&] {
    auto result = ring.acquire_io_slot_for(std::chrono::seconds(2));
    empty.store(!result.has_value(), std::memory_order_release);
    returned.store(true, std::memory_order_release);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ring.flush();
  waiter.join();
  require_condition(returned.load(std::memory_order_acquire), "bounded waiter returned");
  require_condition(empty.load(std::memory_order_acquire), "flush cancelled waiter");
  require_condition(ring.free_credits() == 2 && ring.occupancy() == 0, "flush reset credits");
  require_condition(ring.slot_state(0) == prefill_stage_ring_arbiter::SlotState::Free, "flush reset state");
  auto fresh = ring.try_acquire_io_slot();
  require_condition(fresh && fresh->epoch != a->epoch, "flush advances token epoch");
  require_condition(!ring.mark_io_done(*a), "pre-flush token rejected");
  require_condition(ring.mark_io_done(*fresh), "fresh token accepted");
  return 0;
}
