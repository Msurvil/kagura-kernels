// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace prompt_cache {

struct Key128 {
    std::uint64_t lo;
    std::uint64_t hi;
    bool operator==(const Key128&) const = default;
};

enum class ErrorCode {
    ok,
    miss,
    model_mismatch,
    corrupt,
    too_large,
    no_space,
    io_error
};

// Use one instance per directory and serialize calls. Construction creates
// the directory and recovers it, throwing std::system_error on I/O failure.
class DiskCache {
public:
    static constexpr std::uint64_t header_bytes = 48;

    DiskCache(std::filesystem::path directory, std::uint64_t model_hash,
              std::uint64_t max_disk_bytes);
    ~DiskCache();

    DiskCache(const DiskCache&) = delete;
    DiskCache& operator=(const DiskCache&) = delete;

    [[nodiscard]] ErrorCode put(Key128 key, std::span<const std::byte> payload);
    // On failure the caller's buffer is unchanged.
    [[nodiscard]] ErrorCode get(Key128 key, std::vector<std::byte>& out);

    // Idempotent, process-local eviction protection. Replacement retains a pin.
    [[nodiscard]] ErrorCode pin(Key128 key);
    [[nodiscard]] ErrorCode unpin(Key128 key);
    [[nodiscard]] ErrorCode recover_directory();

    // Includes framing and entries for other models in this directory.
    [[nodiscard]] std::uint64_t used_bytes() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prompt_cache
