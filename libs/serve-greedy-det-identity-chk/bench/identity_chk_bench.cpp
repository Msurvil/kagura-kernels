#include "ledger/http_sse.hpp"
#include "ledger/identity_checker.hpp"
#include "ledger/mock_engine.hpp"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

using namespace ledger::identity;

int main() {
  constexpr std::size_t repetitions = 200;
  std::string stream;
  stream.reserve(2U * 1024U * 1024U);
  for (std::size_t i = 0; i < 8192; ++i) {
    stream += "data: {\"index\":" + std::to_string(i) + ",\"token_id\":7,\"text\":\"stable\"}\n\n";
  }
  const auto parse_start = std::chrono::steady_clock::now();
  std::size_t event_count = 0;
  for (std::size_t run = 0; run < repetitions; ++run) {
    SseParser parser;
    std::vector<SseEvent> events;
    for (std::size_t offset = 0; offset < stream.size(); offset += 37) {
      parser.feed(std::string_view(stream).substr(offset, 37), events);
    }
    parser.finish(events);
    event_count += events.size();
  }
  const auto parse_end = std::chrono::steady_clock::now();

  const auto verify_start = std::chrono::steady_clock::now();
  bool all_passed = true;
  for (std::size_t run = 0; run < repetitions; ++run) {
    MockEngine engine;
    all_passed = IdentityChecker(engine).run().passed && all_passed;
  }
  const auto verify_end = std::chrono::steady_clock::now();

  const double parse_seconds = std::chrono::duration<double>(parse_end - parse_start).count();
  const double verify_seconds = std::chrono::duration<double>(verify_end - verify_start).count();
  const double megabytes = static_cast<double>(stream.size() * repetitions) / 1000000.0;
  std::cout << "sse_bytes=" << stream.size() * repetitions << '\n';
  std::cout << "sse_events=" << event_count << '\n';
  std::cout << "sse_parse_mb_s=" << (megabytes / parse_seconds) << '\n';
  std::cout << "four_gate_runs=" << repetitions << '\n';
  std::cout << "four_gate_total_ms=" << (verify_seconds * 1000.0) << '\n';
  std::cout << "four_gate_avg_ms=" << (verify_seconds * 1000.0 / repetitions) << '\n';
  std::cout << "all_passed=" << (all_passed ? "true" : "false") << '\n';
  return all_passed ? 0 : 1;
}
