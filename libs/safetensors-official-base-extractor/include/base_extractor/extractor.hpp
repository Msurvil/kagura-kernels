#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace base_extractor {

struct Patterns {
    std::vector<std::string> prefixes;
    std::vector<std::string> globs;
    std::vector<std::string> regexes;
};

struct Options {
    Patterns include;
    Patterns exclude;
    bool resume = false;
};

struct Statistics {
    std::uint64_t copied = 0;
    std::uint64_t repacked = 0;
    std::uint64_t dropped = 0;
    std::uint64_t verified = 0;
    std::uint64_t tensors = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t written_bytes = 0;
    std::size_t peak_buffer_bytes = 0;
};

// One writer per destination. Source files must remain immutable across resumes.
// Failures throw exceptions. Published checkpoints can be reused with resume=true.
[[nodiscard]] Statistics extract(const std::filesystem::path& source,
                                 const std::filesystem::path& destination,
                                 const Options& options = {});

// Check the completed index, all shard files and every tensor without the source.
[[nodiscard]] Statistics verify(const std::filesystem::path& destination);

} // namespace base_extractor
