#include "prefill_stage_ring_arbiter/stage_ring.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <utility>

namespace {

using clock_type = std::chrono::steady_clock;

void busy_wait_ns(std::uint64_t nanoseconds) {
  const auto start = clock_type::now();
  while (static_cast<std::uint64_t>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count()) <
         nanoseconds) {
    std::this_thread::yield();
  }
}

template <std::size_t N>
void run_case(std::uint64_t io_ns, std::uint64_t h2d_ns, std::uint64_t compute_ns,
              std::uint64_t handoffs) {
  prefill_stage_ring_arbiter::StageRing<N> ring;
  std::array<clock_type::time_point, N> io_stamps{};
  std::uint64_t measured_latency_ns = 0;
  const auto start = clock_type::now();

  std::thread producer([&] {
    for (std::uint64_t count = 0; count < handoffs;) {
      if (auto token = ring.try_acquire_io_slot()) {
        io_stamps[token->index] = clock_type::now();
        busy_wait_ns(io_ns);
        if (ring.mark_io_done(*token)) {
          ++count;
        }
      } else {
        std::this_thread::yield();
      }
    }
  });
  std::thread mover([&] {
    for (std::uint64_t count = 0; count < handoffs;) {
      if (auto token = ring.try_acquire_h2d_slot()) {
        busy_wait_ns(h2d_ns);
        if (ring.mark_h2d_done(*token)) {
          ++count;
        }
      } else {
        std::this_thread::yield();
      }
    }
  });
  std::thread consumer([&] {
    for (std::uint64_t count = 0; count < handoffs;) {
      if (auto token = ring.try_acquire_compute_slot()) {
        busy_wait_ns(compute_ns);
        const auto finish = clock_type::now();
        measured_latency_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(finish - io_stamps[token->index]).count());
        if (ring.release_compute_slot(*token)) {
          ++count;
        }
      } else {
        std::this_thread::yield();
      }
    }
  });

  producer.join();
  mover.join();
  consumer.join();
  const auto elapsed_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count());
  const auto pipeline_work = static_cast<long double>(handoffs) *
                             static_cast<long double>(io_ns + h2d_ns + compute_ns);
  const auto utilization = elapsed_ns == 0
                               ? 0.0L
                               : 100.0L * pipeline_work / (3.0L * static_cast<long double>(elapsed_ns));
  const auto mean_latency = handoffs == 0 ? 0ULL : measured_latency_ns / handoffs;
  std::printf("%zu,%llu,%llu,%llu,%llu,%.2Lf\n", N,
              static_cast<unsigned long long>(io_ns),
              static_cast<unsigned long long>(h2d_ns),
              static_cast<unsigned long long>(compute_ns),
              static_cast<unsigned long long>(mean_latency), utilization);
}

template <std::size_t... Ns>
void run_sizes(std::uint64_t io_ns, std::uint64_t h2d_ns, std::uint64_t compute_ns,
               std::uint64_t handoffs, std::index_sequence<Ns...>) {
  (run_case<Ns>(io_ns, h2d_ns, compute_ns, handoffs), ...);
}

}  // namespace

int main() {
  constexpr std::uint64_t handoffs = 20000;
  std::puts("slots,io_ns,h2d_ns,compute_ns,mean_handoff_ns,utilization_percent");
  for (const auto ratio : std::array<std::array<std::uint64_t, 3>, 3>{{
           {100, 300, 600}, {300, 300, 300}, {600, 300, 100}}}) {
    std::printf("# latency_ratio=%llu:%llu:%llu\n",
                static_cast<unsigned long long>(ratio[0]),
                static_cast<unsigned long long>(ratio[1]),
                static_cast<unsigned long long>(ratio[2]));
    run_sizes(ratio[0], ratio[1], ratio[2], handoffs, std::index_sequence<2, 3, 4, 8>{});
  }
  return 0;
}
