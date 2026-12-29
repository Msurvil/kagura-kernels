#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

using prefill_stage_ring_arbiter::SlotState;
using prefill_stage_ring_arbiter::StageRing;

int main() {
  StageRing<4> ring;
  require_condition(ring.free_credits() == 4, "initial free credits");
  auto io = ring.try_acquire_io_slot();
  require_condition(io.has_value() && io->ticket == 0 && io->index == 0, "IO ticket zero");
  require_condition(ring.slot_state(0) == SlotState::IoWriting, "IO writing state");
  require_condition(ring.mark_io_done(*io), "mark IO done");
  require_condition(ring.slot_state(0) == SlotState::IoReady, "IO ready state");
  auto h2d = ring.try_acquire_h2d_slot();
  require_condition(h2d.has_value() && h2d->ticket == 0, "H2D ticket zero");
  require_condition(ring.mark_h2d_done(*h2d), "mark H2D done");
  auto compute = ring.try_acquire_compute_slot();
  require_condition(compute.has_value() && compute->ticket == 0, "compute ticket zero");
  require_condition(ring.release_compute_slot(*compute), "release compute");
  require_condition(ring.slot_state(0) == SlotState::Free, "free after compute");
  require_condition(ring.free_credits() == 4 && ring.occupancy() == 0, "credits restored");
  require_condition(!ring.mark_io_done(*io), "stale IO rejected");
  return 0;
}
