// SPDX-License-Identifier: MIT
#pragma once

#include <prompt_cache/disk_cache.hpp>

namespace prompt_cache::storage {

namespace fs = std::filesystem;

struct Id {
    Key128 key;
    std::uint64_t model;
    bool operator==(const Id&) const = default;
};

fs::path filename(Id id);
enum class Kind { other, temporary, entry };
Kind parse_name(const fs::path& basename, Id& id);

// With a null output, validate by streaming with bounded scratch space.
// Otherwise require the on-disk length to match the index before allocating.
ErrorCode read(const fs::path& path, Id id, std::uint64_t& bytes,
               std::vector<std::byte>* out);
bool commit(const fs::path& path, const fs::path& temp, Id id,
            std::span<const std::byte> payload, fs::file_time_type stamp) noexcept;
bool sync_directory(const fs::path& directory);

} // namespace prompt_cache::storage
