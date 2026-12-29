#include "prefill_stage_ring_arbiter/stage_ring.hpp"
#include "test_support.hpp"

#include <atomic>
#include <cstdint>
#include <thread>

int main() {
  constexpr std::uint64_t handoffs = 500000;
  prefill_stage_ring_arbiter::StageRing<4> ring;
  std::atomic<std::uint64_t> io_count{0};
  std::atomic<std::uint64_t> h2d_count{0};
  std::atomic<std::uint64_t> compute_count{0};

  std::thread producer([&] {
    while (io_count.load(std::memory_order_relaxed) < handoffs) {
      if (auto token = ring.try_acquire_io_slot()) {
        require_condition(ring.mark_io_done(*token), "stress IO transition");
        io_count.fetch_add(1, std::memory_order_relaxed);
      } else {
        std::this_thread::yield();
      }
    }
  });
  std::thread mover([&] {
    while (h2d_count.load(std::memory_order_relaxed) < handoffs) {
      if (auto token = ring.try_acquire_h2d_slot()) {
        require_condition(ring.mark_h2d_done(*token), "stress H2D transition");
        h2d_count.fetch_add(1, std::memory_order_relaxed);
      } else {
        std::this_thread::yield();
      }
    }
  });
  std::thread consumer([&] {
    while (compute_count.load(std::memory_order_relaxed) < handoffs) {
      if (auto token = ring.try_acquire_compute_slot()) {
        require_condition(ring.release_compute_slot(*token), "stress compute transition");
        compute_count.fetch_add(1, std::memory_order_relaxed);
      } else {
        std::this_thread::yield();
      }
    }
  });

  producer.join();
  mover.join();
  consumer.join();
  require_condition(io_count == handoffs && h2d_count == handoffs && compute_count == handoffs,
                    "stress handoff counts");
  require_condition(ring.occupancy() == 0 && ring.free_credits() == 4, "stress ring drained");
  return 0;
}
