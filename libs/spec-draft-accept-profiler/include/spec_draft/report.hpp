#pragma once

#include "spec_draft/profiler.hpp"

#include <string>
#include <vector>

namespace spec_draft {

// The presentation formats include derived metrics. The versioned checkpoint
// preserves integer counters and window history for continuing the stream.
[[nodiscard]] std::string to_json(const RoundProfiler& profiler);
[[nodiscard]] std::string to_csv(const RoundProfiler& profiler);
[[nodiscard]] std::vector<std::byte> serialize(const RoundProfiler& profiler);
[[nodiscard]] bool restore(std::span<const std::byte> bytes, RoundProfiler& profiler) noexcept;

} // namespace spec_draft
