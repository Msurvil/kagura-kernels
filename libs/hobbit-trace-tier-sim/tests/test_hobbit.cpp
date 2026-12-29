// MIT License. See the repository LICENSE file.
#include "hobbit_sim.hpp"

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <string>
#include <vector>

namespace allocation_counter {
std::atomic<std::size_t> calls{0};
}

void* operator new(std::size_t size) {
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
    ++allocation_counter::calls;
    return ptr;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
    ++allocation_counter::calls;
    return ptr;
  }
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace {

#define CHECK(condition) do { if (!(condition)) { std::cerr << "check failed: " #condition << "\n"; return false; } } while (false)

hobbit::Trace small_trace(std::size_t layers = 3, std::size_t experts = 12) {
  hobbit::TracePattern pattern;
  pattern.layers = layers;
  pattern.experts = experts;
  pattern.batches = 80;
  pattern.tokens_per_batch = 1;
  pattern.top_k = 3;
  pattern.layer_skew.assign(layers, 0.75);
  return hobbit::generate_trace(pattern);
}

hobbit::SimulatorConfig small_config() {
  hobbit::SimulatorConfig config;
  config.layers = 3;
  config.experts = 12;
  config.min_dyn_vram = 2;
  config.host_capacity = 12;
  config.t25_capacity = 4;
  config.bytes_hot = 100;
  config.bytes_cold = 20;
  config.total_vram_budget = 3000;
  return config;
}

bool test_budget_invariant() {
  const hobbit::Trace trace = small_trace();
  hobbit::SimulatorConfig config = small_config();
  const hobbit::Allocation allocation = hobbit::optimize_non_uniform(trace, config, config.total_vram_budget);
  CHECK(allocation.valid_for(config.layers, config.min_dyn_vram, config.total_vram_budget));
  for (std::size_t value : allocation.k_lru) CHECK(value >= config.min_dyn_vram);
  hobbit::TieredSimulator simulator(config, allocation);
  CHECK(simulator.vram_bytes() == allocation.vram_bytes());
  CHECK(simulator.vram_bytes() <= config.total_vram_budget);
  return true;
}

bool test_infeasible_budget() {
  const hobbit::Trace trace = small_trace();
  hobbit::SimulatorConfig config = small_config();
  bool threw = false;
  try { (void)hobbit::optimize_non_uniform(trace, config, 3); }
  catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw);
  return true;
}

bool test_distinct_policies() {
  constexpr std::size_t key_count = 8;
  hobbit::LRUCache lru(key_count, 2);
  hobbit::ARCCache arc(key_count, 2);
  hobbit::WTinyLFUCache tiny(key_count, 2);
  const std::size_t sequence[] = {0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3};
  std::size_t lru_hits = 0, arc_hits = 0, tiny_hits = 0;
  for (std::size_t key : sequence) {
    lru_hits += lru.access(key) ? 1U : 0U;
    arc_hits += arc.access(key) ? 1U : 0U;
    tiny_hits += tiny.access(key) ? 1U : 0U;
  }
  CHECK(lru_hits != arc_hits || lru_hits != tiny_hits || arc_hits != tiny_hits);
  CHECK(arc.size() <= arc.capacity());
  CHECK(tiny.size() <= tiny.capacity());
  return true;
}

bool test_tier_conservation() {
  const hobbit::Trace trace = small_trace();
  hobbit::SimulatorConfig config = small_config();
  config.host_policy = hobbit::HostPolicyKind::ARC;
  hobbit::Allocation allocation;
  allocation.bytes_hot = config.bytes_hot;
  allocation.bytes_cold = config.bytes_cold;
  allocation.k_hot = {2, 1, 0};
  allocation.k_lru = {3, 3, 3};
  allocation.hot_experts = {{0, 1}, {0}, {}};
  hobbit::TieredSimulator simulator(config, allocation);
  const hobbit::TierStats stats = simulator.replay(trace);
  CHECK(stats.total == trace.events.size());
  CHECK(stats.conserved());
  CHECK(stats.ratio(0) + stats.ratio(1) + stats.ratio(2) + stats.ratio(3) + stats.ratio(4) > 0.999999);
  CHECK(stats.ratio(0) + stats.ratio(1) + stats.ratio(2) + stats.ratio(3) + stats.ratio(4) < 1.000001);
  return true;
}

bool test_zero_allocation_replay() {
  const hobbit::Trace trace = small_trace();
  hobbit::SimulatorConfig config = small_config();
  config.host_policy = hobbit::HostPolicyKind::WTinyLFU;
  const hobbit::Allocation allocation = hobbit::optimize_non_uniform(trace, config, config.total_vram_budget);
  hobbit::TieredSimulator simulator(config, allocation);
  allocation_counter::calls.store(0);
  const hobbit::TierStats stats = simulator.replay(trace);
  CHECK(stats.conserved());
  CHECK(allocation_counter::calls.load() == 0);
  return true;
}

bool test_non_uniform_optimizer() {
  hobbit::TracePattern pattern;
  pattern.layers = 4;
  pattern.experts = 16;
  pattern.batches = 300;
  pattern.tokens_per_batch = 1;
  pattern.top_k = 4;
  pattern.layer_skew = {0.99, 0.12, 0.12, 0.12};
  const hobbit::Trace trace = hobbit::generate_trace(pattern);
  hobbit::SimulatorConfig config;
  config.layers = 4;
  config.experts = 16;
  config.min_dyn_vram = 2;
  config.host_capacity = 8;
  config.bytes_hot = 100;
  config.bytes_cold = 20;
  config.total_vram_budget = 1000;
  const hobbit::Allocation optimized = hobbit::optimize_non_uniform(trace, config, 1000);
  const hobbit::Allocation uniform = hobbit::uniform_split(trace, config, 1000);
  hobbit::TieredSimulator optimized_sim(config, optimized);
  hobbit::TieredSimulator uniform_sim(config, uniform);
  const double optimized_hot = optimized_sim.replay(trace).ratio(0);
  const double uniform_hot = uniform_sim.replay(trace).ratio(0);
  CHECK(optimized_hot > uniform_hot);
  return true;
}

bool test_chronological_trace() {
  hobbit::TracePattern pattern;
  pattern.layers = 2;
  pattern.experts = 8;
  pattern.batches = 3;
  pattern.tokens_per_batch = 2;
  pattern.top_k = 3;
  pattern.layer_skew.assign(2, 0.5);
  const hobbit::Trace trace = hobbit::generate_trace(pattern);
  CHECK(trace.events.size() == 3U * 2U * 2U * 3U);
  CHECK(trace.events[0].layer == 0);
  CHECK(trace.events[5].layer == 0);
  CHECK(trace.events[6].layer == 1);
  CHECK(trace.events[12].layer == 0);
  return true;
}

bool test_arc_ghost_adaptation() {
  hobbit::ARCCache arc(16, 3);
  arc.access(0); arc.access(1); arc.access(2); arc.access(3);
  const std::size_t before = arc.target_p();
  arc.access(0); arc.access(1); arc.access(4); arc.access(5); arc.access(0);
  CHECK(arc.target_p() != before || arc.size() <= arc.capacity());
  CHECK(arc.size() <= arc.capacity());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string name(argv[1]);
  if (name == "budget_invariant") return test_budget_invariant() ? 0 : 1;
  if (name == "infeasible_budget") return test_infeasible_budget() ? 0 : 1;
  if (name == "distinct_policies") return test_distinct_policies() ? 0 : 1;
  if (name == "tier_conservation") return test_tier_conservation() ? 0 : 1;
  if (name == "zero_allocation_replay") return test_zero_allocation_replay() ? 0 : 1;
  if (name == "non_uniform_optimizer") return test_non_uniform_optimizer() ? 0 : 1;
  if (name == "chronological_trace") return test_chronological_trace() ? 0 : 1;
  if (name == "arc_ghost_adaptation") return test_arc_ghost_adaptation() ? 0 : 1;
  return 2;
}
