// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace safetensors {

enum class DType {
    BOOL, U8, I8, F8_E4M3, F8_E5M2, I16, U16, F16, BF16, I32, U32, F32, I64, U64, F64
};

[[nodiscard]] std::string_view dtype_name(DType dtype) noexcept;
[[nodiscard]] std::uint64_t element_size(DType dtype) noexcept;

enum class ErrorCode {
    truncated_prefix, header_too_large, truncated_header, invalid_json, invalid_utf8,
    invalid_schema, duplicate_key, invalid_dtype, invalid_number, limit_exceeded,
    size_overflow, size_mismatch, invalid_range, out_of_bounds, overlap, invalid_options,
    unknown_tensor
};

struct Error {
    ErrorCode code;
    // File cursor at detection for parse errors, request index for planning errors.
    std::uint64_t position;
    [[nodiscard]] std::string_view message() const noexcept;
};

template<class T>
using Result = std::variant<T, Error>;

// Half-open absolute file offsets.
struct ByteRange {
    std::uint64_t begin;
    std::uint64_t end;
    bool operator==(const ByteRange&) const = default;
};

struct Tensor {
    std::string_view name;
    DType dtype;
    std::vector<std::uint64_t> shape;
    ByteRange file_range;
    std::span<const std::byte> bytes;
};

struct MetadataEntry {
    std::string_view key;
    std::string_view value;
};

struct ParseOptions {
    std::uint64_t max_header_bytes = 100'000'000;
    std::size_t max_entries = 1'000'000; // Tensors and metadata pairs combined.
    std::size_t max_rank = 1024;
    bool check_overlap = true;
};

namespace detail { class Parser; }

// Keep the input buffer alive and immutable for the lifetime of this view.
// Names and metadata may also borrow decoded strings owned by the view.
class FileView {
public:
    FileView(FileView&&) noexcept = default;
    FileView& operator=(FileView&&) noexcept = default;
    FileView(const FileView&) = delete;
    FileView& operator=(const FileView&) = delete;

    [[nodiscard]] std::uint64_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] std::uint64_t payload_offset() const noexcept { return payload_offset_; }
    [[nodiscard]] std::span<const Tensor> tensors() const noexcept { return tensors_; }
    [[nodiscard]] std::span<const MetadataEntry> metadata() const noexcept { return metadata_; }
    [[nodiscard]] const Tensor* find(std::string_view name) const noexcept;
    [[nodiscard]] const MetadataEntry* find_metadata(std::string_view key) const noexcept;

private:
    friend class detail::Parser;
    FileView() = default;
    std::uint64_t file_size_ = 0;
    std::uint64_t payload_offset_ = 0;
    std::vector<Tensor> tensors_;
    std::vector<MetadataEntry> metadata_;
    std::vector<std::unique_ptr<std::string>> decoded_;
};

[[nodiscard]] Result<FileView> parse(std::span<const std::byte> file, ParseOptions options = {});

inline constexpr std::uint64_t sector_size = 4096;

struct PlanOptions {
    std::uint64_t max_gap_bytes = 0;             // Gap between aligned reads.
    std::uint64_t max_io_bytes = 8 * 1024 * 1024; // Positive multiple of sector_size.
    std::size_t max_segments = 1'000'000;
    std::size_t max_slices = 1'000'000;
};

struct Segment {
    std::uint64_t offset;
    std::uint64_t size;        // Aligned I/O length, possibly extending past EOF.
    std::uint64_t valid_bytes; // Expected bytes in the file.
    bool operator==(const Segment&) const = default;
};

struct Slice {
    std::size_t request_index;
    std::size_t segment_index;
    std::uint64_t offset_in_segment;
    std::uint64_t offset_in_request;
    std::uint64_t size;
    bool operator==(const Slice&) const = default;
};

struct ReadStats {
    std::uint64_t requested_bytes = 0; // Includes repeats.
    std::uint64_t unique_bytes = 0;
    std::uint64_t io_bytes = 0;        // Includes sector padding and gaps.
    [[nodiscard]] double amplification() const noexcept {
        return unique_bytes == 0 ? 0.0 : static_cast<double>(io_bytes) / static_cast<double>(unique_bytes);
    }
};

struct ReadPlan {
    std::vector<Segment> segments; // Sorted and disjoint.
    std::vector<Slice> slices;     // In request order, then offset order.
    ReadStats stats;
};

[[nodiscard]] Result<ReadPlan> plan_reads(std::span<const ByteRange> requests,
                                          std::uint64_t file_size, PlanOptions options = {});
[[nodiscard]] Result<ReadPlan> plan_tensors(const FileView& file,
                                            std::span<const std::string_view> names,
                                            PlanOptions options = {});

} // namespace safetensors
