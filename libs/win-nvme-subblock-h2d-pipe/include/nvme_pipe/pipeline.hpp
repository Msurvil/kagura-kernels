#pragma once

#include "nvme_pipe/splitter.hpp"

#include <chrono>
#include <filesystem>
#include <memory>
#include <span>

namespace nvme_pipe {

inline constexpr std::size_t min_queue_depth = 8;
inline constexpr std::size_t max_queue_depth = 24;
inline constexpr std::size_t max_requests = 64;
using RequestId = std::uint64_t;
inline constexpr RequestId invalid_request = 0;

struct PipelineConfig {
    std::size_t queue_depth = 16;
    std::size_t chunk_size = default_chunk_size;
};

// Each lane serves one read at a time. The extra delay applies to block zero
// of each parent. Equal deadlines are resolved in issue order.
struct LatencyModel {
    std::size_t lanes = 1;
    std::chrono::microseconds per_read{};
    std::chrono::microseconds first_extra{};
};

struct MemorySource {
    std::span<const std::byte> bytes;
    LatencyModel latency{};
};

namespace detail {
class Engine;
}

class StageCompletion {
public:
    StageCompletion() = default;

    // A deferred copy calls finish once it has stopped using the source.
    // A duplicate or obsolete completion returns false. The pipeline must live.
    bool finish(bool success = true) const noexcept;

private:
    friend class detail::Engine;
    StageCompletion(detail::Engine* engine, std::size_t slot, std::uint64_t generation)
        : engine_(engine), slot_(slot), generation_(generation) {}

    detail::Engine* engine_ = nullptr;
    std::size_t slot_ = 0;
    std::uint64_t generation_ = 0;
};

struct StageView {
    RequestId request_id;
    Subblock block;
    std::span<const std::byte> bytes; // Exactly the requested slice
};

// Callbacks run serially in read completion order, outside pipeline locks.
// For deferred work, copy the view and token, then signal the token only
// after the source is safe to reuse. In all other cases it expires on return.
enum class StageResult { complete, failed, deferred };
using StageCallback = StageResult (*)(void* context, const StageView& view, StageCompletion done);

enum class Status { ok, invalid_id, short_read, read_error, stage_error };

struct RequestResult {
    Status status = Status::invalid_id;
    std::uint64_t blocks = 0;
    std::uint64_t staged = 0; // Successfully staged blocks
    int native_error = 0;
};

class StreamingOverlapPipeline {
public:
    // The memory source must remain valid and immutable until destruction.
    explicit StreamingOverlapPipeline(MemorySource source, PipelineConfig config = {});
    explicit StreamingOverlapPipeline(const std::filesystem::path& file, PipelineConfig config = {});
    // Drains even requests without a consuming wait, including deferred work.
    ~StreamingOverlapPipeline();

    StreamingOverlapPipeline(const StreamingOverlapPipeline&) = delete;
    StreamingOverlapPipeline& operator=(const StreamingOverlapPipeline&) = delete;

    // Returns invalid_request if all parent slots are occupied. Callbacks may
    // begin before this function returns. Keep context alive through the wait.
    [[nodiscard]] RequestId try_submit(std::uint64_t offset, std::uint64_t length,
                                       StageCallback callback, void* context = nullptr);
    [[nodiscard]] bool ready(RequestId id) const;
    // One consuming wait per accepted ID. Invalid or claimed IDs return invalid_id.
    [[nodiscard]] RequestResult wait_request(RequestId id);

private:
    std::unique_ptr<detail::Engine> engine_;
};

} // namespace nvme_pipe
