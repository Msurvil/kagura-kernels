#pragma once

#include "streamcopy/sha256.hpp"

#include <filesystem>
#include <optional>

namespace streamcopy {

struct Options {
    std::size_t buffer_size = 4 * 1024 * 1024;
    std::size_t buffer_count = 4;
    std::uint64_t checkpoint_bytes = 64 * 1024 * 1024;
    std::optional<Digest> expected_sha256;

    // Runs on the calling thread after each durable, nonempty checkpoint.
    // Return false to leave the verified prefix on disk without publishing it.
    bool (*progress)(std::uint64_t completed, std::uint64_t total, void* context) = nullptr;
    void* context = nullptr;
};

struct Result {
    std::uint64_t completed;
    std::uint64_t resumed_from;
    Digest sha256;
    bool published;
};

class StreamCopier {
public:
    explicit StreamCopier(Options options = {});

    [[nodiscard]] Result copy(const std::filesystem::path& source,
                              const std::filesystem::path& destination) const;

private:
    Options options_;
};

// Explicit readback for independent audits of stored data.
[[nodiscard]] Digest hash_file(const std::filesystem::path& path);

} // namespace streamcopy
