#pragma once
#include "eval_logit_snapshot_codec/snapshot_codec.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

namespace test_common {
using namespace eval_logit_snapshot_codec;

inline Snapshot make_snapshot(std::uint64_t prompt, std::uint32_t step, std::uint16_t count = 32) {
  Snapshot s;
  s.prompt_id = prompt;
  s.prompt_hash = prompt;
  s.step_idx = step;
  s.count = count;
  s.max_logit = 4.0F - static_cast<float>(step) * 0.01F;
  s.logsumexp = 6.25 + static_cast<double>(step) * 0.002;
  s.tail_mass = 0.0125F;
  for (std::size_t i = 0; i < count; ++i) {
    s.token_ids[i] = static_cast<std::uint32_t>(prompt * 17U + i * 3U + 1U);
    s.logits[i] = s.max_logit - static_cast<float>(i) * 0.071F - static_cast<float>((step + i) % 3) * 0.003F;
  }
  s.logits[0] = s.max_logit;
  return s;
}

inline bool equal_fp32(const Snapshot& a, const Snapshot& b) {
  if (a.prompt_id != b.prompt_id || a.prompt_hash != b.prompt_hash || a.step_idx != b.step_idx ||
      a.count != b.count || std::bit_cast<std::uint32_t>(a.max_logit) != std::bit_cast<std::uint32_t>(b.max_logit) ||
      std::bit_cast<std::uint64_t>(a.logsumexp) != std::bit_cast<std::uint64_t>(b.logsumexp) ||
      std::bit_cast<std::uint32_t>(a.tail_mass) != std::bit_cast<std::uint32_t>(b.tail_mass)) return false;
  for (std::size_t i = 0; i < a.count; ++i)
    if (a.token_ids[i] != b.token_ids[i] || std::bit_cast<std::uint32_t>(a.logits[i]) != std::bit_cast<std::uint32_t>(b.logits[i])) return false;
  return true;
}

inline std::string encode(const WriterOptions& options, const Snapshot& snapshot) {
  std::ostringstream stream(std::ios::binary);
  SnapshotWriter writer(stream, options);
  if (!writer.write(snapshot) || !writer.finish()) return {};
  return stream.str();
}
}  // namespace test_common
