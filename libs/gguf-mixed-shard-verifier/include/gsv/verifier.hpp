#pragma once

#include "gsv/digest.hpp"
#include "gsv/format.hpp"

#include <filesystem>
#include <iosfwd>
#include <map>
#include <optional>
#include <vector>

namespace gsv {

struct Options {
    bool strict_sectors = false;
};

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t type{};
    std::uint64_t offset{}; // Relative to the start of the shard's data area.
    std::uint64_t bytes{};
};

struct Shard {
    std::filesystem::path path;
    std::uint16_t index{};
    std::uint32_t alignment{};
    std::uint64_t data_offset{};
    std::uint64_t file_bytes{};
    std::vector<Tensor> tensors; // Physical order within this shard.
};

struct Archive {
    std::string architecture;
    std::map<std::string, std::uint32_t> topology;
    std::vector<Shard> shards; // Ordered by split.no.
};

struct ShardDigests {
    Digest file;
    std::vector<Digest> tensors;
};

struct Report {
    Archive archive;
    std::vector<ShardDigests> digests; // Same order as archive.shards and their tensors.
};

// A path denotes one complete file or one directory of .gguf files.
[[nodiscard]] Archive inspect(const std::filesystem::path& path, Options options = {});
[[nodiscard]] Archive inspect(std::span<const std::filesystem::path> files, Options options = {});
[[nodiscard]] Report verify(const std::filesystem::path& path, Options options = {});
[[nodiscard]] Report verify(std::span<const std::filesystem::path> files, Options options = {});

void check_topology(const Archive& first, const Archive& second);

// Input starts at byte zero. Supply one output per tensor and nonempty scratch space.
[[nodiscard]] Digest hash_shard(std::istream& input, const Shard& shard,
                                std::span<std::byte> scratch, std::span<Digest> outputs);

// A manifest can also bind an ordered pair of companion archives.
void write_manifest(std::ostream& output, const Report& primary, const Report* companion = nullptr);
void check_manifest(std::istream& input, const Report& primary, const Report* companion = nullptr);

} // namespace gsv
