#include "hsp/hotset_profile.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main() {
  constexpr std::size_t layers = 16;
  constexpr std::size_t experts = 128;
  constexpr std::size_t events = 1'000'000;
  hsp::HotsetProfile profile(layers, experts, 250'000.0, 4096);
  std::uint64_t state = 0x123456789abcdef0ULL;
  const auto next = [&state]() {
    state ^= state << 7;
    state ^= state >> 9;
    state ^= state << 8;
    return state;
  };
  const auto update_start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < events; ++i) {
    const auto value = next();
    profile.update(static_cast<std::size_t>(value % layers),
                   static_cast<std::size_t>((value >> 8) % experts),
                   0.25 + static_cast<double>((value >> 16) & 0xffU) / 256.0);
  }
  const auto update_end = std::chrono::steady_clock::now();
  const auto encode_start = std::chrono::steady_clock::now();
  const auto bytes = hsp::encode(profile);
  const auto encode_end = std::chrono::steady_clock::now();
  const auto decode_start = std::chrono::steady_clock::now();
  const auto restored = hsp::decode(bytes);
  const auto decode_end = std::chrono::steady_clock::now();

  std::vector<hsp::ReplayEvent> trace;
  trace.reserve(100'000);
  state = 0x0f1e2d3c4b5a6978ULL;
  for (std::size_t i = 0; i < trace.capacity(); ++i) {
    const auto value = next();
    trace.push_back({static_cast<std::uint32_t>(value % layers),
                     static_cast<std::uint32_t>((value >> 12) % experts)});
  }
  const auto plan = restored.compute_warm_plan(8);
  std::size_t hits = 0;
  for (const auto& event : trace) {
    const auto& layer_plan = plan[event.layer];
    for (const auto expert : layer_plan) {
      if (expert == event.expert) {
        ++hits;
        break;
      }
    }
  }
  const double update_seconds = std::chrono::duration<double>(update_end - update_start).count();
  const double encode_us = std::chrono::duration<double, std::micro>(encode_end - encode_start).count();
  const double decode_us = std::chrono::duration<double, std::micro>(decode_end - decode_start).count();
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "events " << events << "\n";
  std::cout << "update throughput Mevents/s " << (static_cast<double>(events) / update_seconds / 1e6) << "\n";
  std::cout << "encode us " << encode_us << "\n";
  std::cout << "decode us " << decode_us << "\n";
  std::cout << "file size bytes " << bytes.size() << "\n";
  std::cout << "replay warm-start hit rate " << (100.0 * static_cast<double>(hits) / trace.size()) << "%\n";
  return 0;
}
