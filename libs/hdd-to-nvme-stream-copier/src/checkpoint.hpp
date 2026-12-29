#pragma once

#include "native_file.hpp"
#include "streamcopy/sha256.hpp"

namespace streamcopy::detail {

struct Paths {
    explicit Paths(const fs::path& destination);
    fs::path directory, part, manifest, temporary;
};

void hash_bytes(File& file, Sha256& hash, std::uint64_t length, std::span<std::byte> scratch);

class Checkpoints {
public:
    Checkpoints(const Paths& paths, Identity source, std::uint64_t interval)
        : paths_(paths), source_(source), interval_(interval) {}

    // Rebuild the live hash from the saved destination prefix without
    // seeking backwards on cold storage. Check every recorded boundary.
    Sha256 restore(File& data, std::span<std::byte> scratch, bool installed);
    void save(std::uint64_t next, const Digest& prefix);

private:
    const Paths& paths_;
    Identity source_;
    std::uint64_t interval_;
    std::uint64_t offset_ = 0;
};

} // namespace streamcopy::detail
