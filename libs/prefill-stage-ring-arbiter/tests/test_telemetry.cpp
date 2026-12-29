#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

int main() {
  prefill_stage_ring_arbiter::StageRing<3> ring;
  require_condition(!ring.try_acquire_h2d_slot(), "H2D empty probe");
  require_condition(!ring.try_acquire_compute_slot(), "compute empty probe");
  auto a = ring.try_acquire_io_slot();
  auto b = ring.try_acquire_io_slot();
  auto c = ring.try_acquire_io_slot();
  require_condition(a && b && c, "telemetry fill");
  require_condition(!ring.try_acquire_io_slot(), "IO starved probe");
  require_condition(ring.mark_io_done(*a), "telemetry IO done");
  auto h = ring.try_acquire_h2d_slot();
  require_condition(h && ring.mark_h2d_done(*h), "telemetry H2D done");
  auto compute = ring.try_acquire_compute_slot();
  require_condition(compute && ring.release_compute_slot(*compute), "telemetry compute done");
  const auto snapshot = ring.telemetry();
  require_condition(snapshot.io_starved > 0, "IO telemetry");
  require_condition(snapshot.h2d_stalled_on_slot_credit > 0, "H2D telemetry");
  require_condition(snapshot.compute_starved_waiting_for_h2d > 0, "compute telemetry");
  require_condition(snapshot.occupancy_histogram[0] > 0 && snapshot.occupancy_histogram[3] > 0,
                    "occupancy histogram");
  return 0;
}
