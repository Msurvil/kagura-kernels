#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mxpack {

struct Options {
    std::filesystem::path index; // Either an index or a list of direct shards.
    std::vector<std::filesystem::path> shards;
    std::filesystem::path output;
    std::optional<std::pair<std::uint32_t, std::uint32_t>> layer_range; // Inclusive
    std::vector<std::uint32_t> expert_id_whitelist;
    std::vector<std::uint32_t> layer_order;
    std::vector<std::uint32_t> expert_order;
    std::size_t buffer_bytes = 8 * 1024 * 1024;
    unsigned num_threads = 2;
    bool resume = false;
    // Stop cleanly after this many new entries, leaving a resumable checkpoint.
    std::optional<std::size_t> stop_after;
};

struct Stats {
    std::size_t entries = 0;
    std::size_t resumed = 0;
    std::size_t written = 0;
    std::uint64_t bytes_written = 0; // Interleaved bytes, excluding sector padding
    std::size_t pool_bytes = 0;
    std::size_t peak_in_flight = 0;
    bool complete = false;
};

Stats repack(const Options& options);
// Verify this tool's GGUF schema, directory, checksums and padding. Returns tensor count.
std::size_t verify(const std::filesystem::path& path);
std::uint32_t crc32c(std::span<const std::byte> bytes);

} // namespace mxpack
