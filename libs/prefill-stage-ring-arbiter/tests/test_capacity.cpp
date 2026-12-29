#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

int main() {
  prefill_stage_ring_arbiter::StageRing<2> ring;
  auto first = ring.try_acquire_io_slot();
  auto second = ring.try_acquire_io_slot();
  require_condition(first && second, "two slots acquired");
  require_condition(!ring.try_acquire_io_slot(), "third slot denied");
  require_condition(ring.free_credits() == 0, "credit exhausted");
  require_condition(ring.mark_io_done(*first), "first IO complete");
  auto h2d = ring.try_acquire_h2d_slot();
  require_condition(h2d && h2d->ticket == first->ticket, "FIFO H2D slot");
  require_condition(ring.mark_h2d_done(*h2d), "first H2D complete");
  auto compute = ring.try_acquire_compute_slot();
  require_condition(compute.has_value(), "first compute available");
  require_condition(ring.release_compute_slot(*compute), "first release");
  auto next = ring.try_acquire_io_slot();
  require_condition(next && next->ticket == 2 && next->index == 0 && next->generation == 1,
                    "generation advances after wrap");
  return 0;
}
