#pragma once

#include "convert.hpp"
#include <filesystem>
#include <limits>

namespace stgguf {
inline constexpr std::size_t memory_limit = 16 * 1024 * 1024;
inline constexpr std::size_t max_header_bytes = 4 * 1024 * 1024;
inline constexpr std::size_t max_tensors = 32768;
inline constexpr std::size_t max_shards = 4096;

struct Options {
    Target target = Target::preserve;
    // Pause once this many tensors in total are durable, including replayed ones.
    std::uint64_t stop_after = std::numeric_limits<std::uint64_t>::max();
};

struct Result {
    bool complete = false;
    std::size_t peak_buffer_bytes = 0;
    std::uint64_t resumed_tensors = 0;
    std::uint64_t written_tensors = 0;
    std::uint64_t source_bytes = 0; // Newly streamed payload only
    std::uint64_t output_bytes = 0;
};

// Shard order is significant. Inputs must remain immutable, including across restarts.
// Throws on malformed input, a mismatched checkpoint or any I/O failure.
[[nodiscard]] Result convert(std::span<const std::filesystem::path> shards,
                             const std::filesystem::path& output, Options options = {});
} // namespace stgguf
