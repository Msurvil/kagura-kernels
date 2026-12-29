#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ledger::identity {

struct FaultConfig {
  bool batch_order_perturbation = false;
  bool state_leak_after_batch = false;
  bool floating_point_jitter = false;
};

struct Token {
  std::uint32_t id = 0;
  std::string text;
};

struct Generation {
  std::vector<Token> tokens;
  std::string sse_transcript;
};

class MockEngine {
 public:
  explicit MockEngine(FaultConfig faults = {});

  Generation generate_solo(std::string_view prompt, std::size_t token_count);
  std::vector<Generation> generate_batch(const std::vector<std::string>& prompts,
                                         std::size_t token_count);
  void reset();
  const FaultConfig& faults() const noexcept { return faults_; }

 private:
  std::uint64_t seed_for(std::string_view prompt) const noexcept;
  Token token_for(std::uint64_t seed, std::size_t index, std::size_t batch_slot,
                  bool batched);
  static std::string make_transcript(const std::vector<Token>& tokens);

  FaultConfig faults_;
  std::uint64_t call_count_ = 0;
  std::uint64_t leak_epoch_ = 0;
};

}  // namespace ledger::identity
