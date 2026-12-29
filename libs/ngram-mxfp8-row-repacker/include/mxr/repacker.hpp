#pragma once

#include "mxr/io.hpp"

namespace mxr {

struct PackOptions {
    std::uint32_t alignment = 64;
    Bytes metadata{};
    bool allow_avx2 = true;
};

enum class PackMode { replace, resumable };

struct PackResult {
    Header header;
    std::uint64_t rows_reused;
};

// Reuse across operations, one operation at a time. All staging memory
// and the prefetch worker are acquired during construction.
class RowRepacker {
public:
    static constexpr std::size_t default_workspace = 8u << 20;
    static constexpr std::size_t max_workspace = 16u << 20;

    explicit RowRepacker(std::size_t workspace = default_workspace);
    ~RowRepacker();
    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

    // Direct sinks are caller-owned and may contain partial data on error.
    // Input regions and output sinks must have independent storage.
    Header pack(Region codes, Region scales, Sink& output,
                Shape shape, PackOptions options = {});
    Header unpack(const Source& input, Sink& codes, Sink& scales);

    // Stage in the destination directory and publish only after validation.
    // Resumable packing reserves <destination>.part across failed calls.
    PackResult pack_files(const FileRegion& codes, const FileRegion& scales,
                          const std::filesystem::path& destination, Shape shape,
                          PackOptions options = {}, PackMode mode = PackMode::replace);
    Header unpack_files(const std::filesystem::path& input,
                        const std::filesystem::path& codes,
                        const std::filesystem::path& scales);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mxr
