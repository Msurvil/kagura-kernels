#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

#include <array>
#include <type_traits>

using prefill_stage_ring_arbiter::SlotState;

int main() {
  static_assert(prefill_stage_ring_arbiter::StageRing<2>::capacity == 2);
  static_assert(prefill_stage_ring_arbiter::StageRing<16>::capacity == 16);
  static_assert(std::is_nothrow_default_constructible_v<prefill_stage_ring_arbiter::StageRing<4>>);
  prefill_stage_ring_arbiter::StageRing<16> ring;
  require_condition(ring.free_credits() == 16, "maximum capacity credits");
  require_condition(ring.slot_state(16) == SlotState::Free, "out of range state is safe");
  prefill_stage_ring_arbiter::SlotToken invalid;
  require_condition(!ring.mark_io_done(invalid), "invalid token rejected");
  auto token = ring.acquire_io_slot_for(std::chrono::nanoseconds(0));
  require_condition(token && token->generation == 0, "zero timeout acquisition");
  require_condition(ring.mark_io_done(*token), "boundary IO");
  auto h2d = ring.acquire_h2d_slot_for(std::chrono::milliseconds(1));
  require_condition(h2d && ring.mark_h2d_done(*h2d), "boundary H2D");
  auto compute = ring.acquire_compute_slot_for(std::chrono::milliseconds(1));
  require_condition(compute && ring.release_compute_slot(*compute), "boundary compute");
  return 0;
}
