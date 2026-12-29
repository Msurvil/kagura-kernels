// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace gguf_dual {

using Bytes = std::span<const std::byte>;

struct FileView {
    std::uint32_t file_handle_id;
    Bytes bytes;
};

enum class PrecisionChoice : std::uint8_t { Core, Tier };
enum class Projection : std::uint8_t { Gate, Up, Down, Unknown };
inline constexpr std::array projections{Projection::Gate, Projection::Up, Projection::Down};

struct Topology {
    std::uint32_t num_layers, num_experts, hidden_dim, inter_dim;
    bool operator==(const Topology&) const = default;
};

struct TensorSpan {
    std::uint32_t shard_id;
    std::uint32_t file_handle_id;
    std::uint64_t file_offset;
    std::uint64_t byte_len;
    std::uint32_t ggml_type;
};

struct ExpertSpans {
    TensorSpan gate, up, down;
    // Precondition: projection is one of Gate, Up, Down.
    const TensorSpan& operator[](Projection projection) const noexcept {
        return projection == Projection::Gate ? gate : projection == Projection::Up ? up : down;
    }
};

struct DualExpertEntry {
    ExpertSpans core, tier;
    const ExpertSpans& select(PrecisionChoice choice) const noexcept {
        return choice == PrecisionChoice::Core ? core : tier;
    }
};

enum class ErrorCode {
    None, FileSet, Magic, Version, Truncated, Overflow, Metadata, Alignment,
    TensorName, TensorType, TensorShape, TensorBounds, Overlap, Duplicate,
    LayerCount, ExpertCount, HiddenDim, InterDim, MissingLayer, MissingProjection,
    Precision, Allocation
};

inline constexpr auto unknown_id = (std::numeric_limits<std::uint32_t>::max)();

struct TopologyError {
    ErrorCode code = ErrorCode::None;
    std::string_view detail; // Static storage. No references to the input files.
    PrecisionChoice source = PrecisionChoice::Core;
    std::uint32_t shard_id = unknown_id, file_handle_id = unknown_id;
    std::uint64_t file_offset = 0;
    std::uint32_t layer = unknown_id, expert = unknown_id;
    Projection projection = Projection::Unknown;
    std::uint64_t expected = 0, actual = 0;

    explicit operator bool() const noexcept { return code != ErrorCode::None; }
};

class DualExpertIndex {
public:
    // Strong guarantee: a failed build leaves the previous index intact.
    [[nodiscard]] TopologyError build(std::span<const FileView> core,
                                      std::span<const FileView> tier) noexcept;
    [[nodiscard]] TopologyError build(Bytes core, Bytes tier) noexcept {
        const FileView high{0, core}, low{1, tier};
        return build({&high, 1}, {&low, 1});
    }

    [[nodiscard]] Topology topology() const noexcept { return topology_; }
    [[nodiscard]] std::span<const DualExpertEntry> entries() const noexcept { return entries_; }
    [[nodiscard]] const DualExpertEntry* lookup(std::uint32_t layer,
                                               std::uint32_t expert) const noexcept {
        if (layer >= topology_.num_layers || expert >= topology_.num_experts || entries_.empty())
            return nullptr;
        return &entries_[static_cast<std::size_t>(layer) * topology_.num_experts + expert];
    }

private:
    Topology topology_{};
    std::vector<DualExpertEntry> entries_;
};

inline constexpr std::uint64_t sector_bytes = 4096;

struct Request {
    std::uint32_t layer, expert;
    PrecisionChoice precision;
};

struct ReadSegment {
    std::uint32_t file_handle_id;
    std::uint64_t aligned_offset, aligned_len;
};

struct Scatter {
    std::size_t request_idx;
    Projection projection;
    std::size_t segment_idx;
    std::uint64_t sub_offset, byte_len, projection_offset;
};

struct PlanOptions {
    std::uint64_t max_gap_bytes = 0;
    std::uint64_t max_io_bytes = (std::numeric_limits<std::uint64_t>::max)();
};

enum class PlanError {
    None, InvalidRequest, InvalidLimit, ScratchCapacity, SegmentCapacity, ScatterCapacity, Overflow
};

struct PlanResult {
    PlanError error = PlanError::None;
    std::size_t segment_count = 0, scatter_count = 0;
    [[nodiscard]] bool ok() const noexcept { return error == PlanError::None; }
};

// All buffers must be disjoint. Scratch needs 3 slots per request. On output
// capacity errors the corresponding count reports the required number of slots.
// On success, scatter is ordered by request, then projection, then projection_offset.
[[nodiscard]] PlanResult plan_reads(const DualExpertIndex& index, std::span<const Request> requests,
                                    std::span<ReadSegment> scratch, std::span<ReadSegment> segments,
                                    std::span<Scatter> scatter, PlanOptions options = {}) noexcept;

} // namespace gguf_dual
