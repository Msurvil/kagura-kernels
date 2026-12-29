#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

int main() {
  prefill_stage_ring_arbiter::StageRing<4> ring;
  prefill_stage_ring_arbiter::SlotToken io[4];
  for (int i = 0; i < 4; ++i) {
    auto token = ring.try_acquire_io_slot();
    require_condition(token && token->ticket == static_cast<unsigned>(i), "IO FIFO acquisition");
    io[i] = *token;
  }
  for (int i = 3; i >= 0; --i) {
    require_condition(ring.mark_io_done(io[i]), "out of order IO completion");
  }
  for (int i = 0; i < 4; ++i) {
    auto h2d = ring.try_acquire_h2d_slot();
    require_condition(h2d && h2d->ticket == static_cast<unsigned>(i), "H2D FIFO priority");
    require_condition(ring.mark_h2d_done(*h2d), "H2D completion");
    auto compute = ring.try_acquire_compute_slot();
    require_condition(compute && compute->ticket == static_cast<unsigned>(i), "compute FIFO priority");
    require_condition(ring.release_compute_slot(*compute), "compute release");
  }
  require_condition(ring.occupancy() == 0, "FIFO drain occupancy");
  return 0;
}
