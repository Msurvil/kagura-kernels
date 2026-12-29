#include "ledger/mock_engine.hpp"

#include <array>
#include <sstream>

namespace ledger::identity {
namespace {

constexpr std::array<std::string_view, 24> kVocabulary{
    "the", "a", "compact", "deterministic", "engine", "returns", "the", "same",
    "token", "for", "each", "prompt", "and", "position", "with", "stable",
    "state", "across", "runs", "batch", "isolation", "checked", "exactly", "today"};

std::uint64_t mix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

std::uint64_t fnv1a(std::string_view text) noexcept {
  std::uint64_t hash = 1469598103934665603ULL;
  for (unsigned char byte : text) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

}  // namespace

MockEngine::MockEngine(FaultConfig faults) : faults_(faults) {}

std::uint64_t MockEngine::seed_for(std::string_view prompt) const noexcept {
  return mix64(fnv1a(prompt) ^ 0x4c45444745525f49ULL);
}

Token MockEngine::token_for(std::uint64_t seed, std::size_t index, std::size_t batch_slot,
                            bool batched) {
  std::uint64_t value = mix64(seed + static_cast<std::uint64_t>(index) * 0x517cc1b727220a95ULL);
  std::uint32_t id = static_cast<std::uint32_t>(value % kVocabulary.size());

  if (faults_.batch_order_perturbation && batched && batch_slot == 0 && index == 0) {
    id = static_cast<std::uint32_t>((id + 1U) % kVocabulary.size());
  }
  if (faults_.state_leak_after_batch && !batched && leak_epoch_ != 0 && index == 0) {
    id = static_cast<std::uint32_t>((id + leak_epoch_) % kVocabulary.size());
  }
  if (faults_.floating_point_jitter && ((call_count_ + index) & 1U) != 0U) {
    id = static_cast<std::uint32_t>((id + 3U) % kVocabulary.size());
  }
  return Token{id, std::string(kVocabulary[id])};
}

std::string MockEngine::make_transcript(const std::vector<Token>& tokens) {
  std::string result;
  result.reserve(tokens.size() * 48U + 16U);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    result += "data: {\"index\":";
    result += std::to_string(i);
    result += ",\"token_id\":";
    result += std::to_string(tokens[i].id);
    result += ",\"text\":\"";
    result += tokens[i].text;
    result += "\"}\n\n";
  }
  result += "data: [DONE]\n\n";
  return result;
}

Generation MockEngine::generate_solo(std::string_view prompt, std::size_t token_count) {
  ++call_count_;
  Generation generation;
  generation.tokens.reserve(token_count);
  const std::uint64_t seed = seed_for(prompt);
  for (std::size_t i = 0; i < token_count; ++i) {
    generation.tokens.push_back(token_for(seed, i, 0, false));
  }
  generation.sse_transcript = make_transcript(generation.tokens);
  return generation;
}

std::vector<Generation> MockEngine::generate_batch(const std::vector<std::string>& prompts,
                                                   std::size_t token_count) {
  ++call_count_;
  std::vector<Generation> result;
  result.reserve(prompts.size());
  for (std::size_t slot = 0; slot < prompts.size(); ++slot) {
    Generation generation;
    generation.tokens.reserve(token_count);
    const std::uint64_t seed = seed_for(prompts[slot]);
    for (std::size_t i = 0; i < token_count; ++i) {
      generation.tokens.push_back(token_for(seed, i, slot, true));
    }
    generation.sse_transcript = make_transcript(generation.tokens);
    result.push_back(std::move(generation));
  }
  if (faults_.state_leak_after_batch) ++leak_epoch_;
  return result;
}

void MockEngine::reset() {
  call_count_ = 0;
  leak_epoch_ = 0;
}

}  // namespace ledger::identity
