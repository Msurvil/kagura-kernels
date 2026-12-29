// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <type_traits>
#include <utility>

namespace subblock {

inline constexpr std::size_t sector_bytes = 4096;
inline constexpr std::size_t default_chunk_bytes = 512 * 1024;
inline constexpr std::size_t default_queue_depth = 16;

struct LogicalSpan {
    std::uint64_t logical_req_id;
    std::uint64_t file_offset;
    std::size_t byte_len;
};

struct Chunk {
    std::uint64_t logical_req_id;
    std::size_t chunk_idx;
    std::size_t dst_offset;
    std::size_t byte_len;
};

struct Subblock : Chunk {
    std::uint64_t read_offset;
    std::size_t read_bytes;
    std::size_t prefix_bytes;
};

class SubblockPlanner {
public:
    explicit SubblockPlanner(std::size_t chunk_bytes = default_chunk_bytes,
                             std::size_t queue_depth = default_queue_depth);
    std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    std::size_t queue_depth() const noexcept { return queue_depth_; }
    std::size_t chunk_count(std::size_t bytes) const noexcept;
    bool valid(LogicalSpan request) const noexcept;
    std::optional<Subblock> plan(LogicalSpan request, std::size_t chunk_idx) const noexcept;

private:
    std::size_t chunk_bytes_;
    std::size_t queue_depth_;
};

struct ReadOp {
    std::size_t slot;
    Subblock block;
    std::span<std::byte> buffer;  // Aligned, exactly block.read_bytes long.
};

struct Completion {
    std::size_t slot;
    std::size_t transferred;
    int native_error = 0;
};

// Exclusive to one run at a time. A submit either returns its completion
// inline, or owes exactly one completion via wait(). Slots are < capacity().
class ReadEngine {
public:
    explicit ReadEngine(std::size_t capacity);
    ReadEngine(const ReadEngine&) = delete;
    ReadEngine& operator=(const ReadEngine&) = delete;
    virtual ~ReadEngine() = default;
    std::size_t capacity() const noexcept { return capacity_; }
    virtual std::optional<Completion> submit(ReadOp op) noexcept = 0;
    virtual Completion wait() noexcept = 0;

private:
    std::size_t capacity_;
};

enum class Order { eager, in_order };
enum class Status { success, cancelled, invalid_range, short_read, io_error };

struct Result {
    Status status = Status::success;
    std::size_t chunks_ready = 0;
    std::size_t bytes_ready = 0;
    std::size_t failed_chunk = 0;  // Valid on short_read or io_error.
    int native_error = 0;
};

struct Request {
    Request(std::uint64_t id, std::uint64_t offset, std::span<std::byte> dst,
            std::stop_token stop = {}) noexcept
        : logical_req_id(id), file_offset(offset), destination(dst), cancellation(std::move(stop)) {}

    std::uint64_t logical_req_id;
    std::uint64_t file_offset;
    std::span<std::byte> destination;
    std::stop_token cancellation;
    Result result{};

    LogicalSpan span() const noexcept {
        return {logical_req_id, file_offset, destination.size()};
    }

private:
    friend class StreamPipeline;
    std::size_t submitted_ = 0;
};

struct ChunkEvent : Chunk {
    std::span<const std::byte> bytes;
};

class StreamPipeline {
public:
    explicit StreamPipeline(SubblockPlanner planner = SubblockPlanner{});
    ~StreamPipeline();
    StreamPipeline(const StreamPipeline&) = delete;
    StreamPipeline& operator=(const StreamPipeline&) = delete;

    // Drains all submitted reads. Callbacks run serially on the calling thread.
    // The caller owns disjoint destinations and must keep them alive through
    // run() and any downstream use. Do not mutate requests or reenter run().
    template<class F>
    bool run(ReadEngine& engine, std::span<Request> requests, F&& on_chunk_ready,
             Order order = Order::eager) noexcept {
        static_assert(std::is_nothrow_invocable_v<F&, ChunkEvent>,
                      "on_chunk_ready must accept a ChunkEvent and be noexcept");
        auto invoke = [&](ChunkEvent event) noexcept { std::invoke(on_chunk_ready, std::move(event)); };
        return drive(engine, requests, order, &invoke, [](void* context, ChunkEvent event) noexcept {
            (*static_cast<decltype(invoke)*>(context))(event);
        });
    }

private:
    struct Slot;
    struct AlignedDelete {
        void operator()(std::byte* ptr) const noexcept;
    };
    using Callback = void (*)(void*, ChunkEvent) noexcept;
    bool drive(ReadEngine&, std::span<Request>, Order, void*, Callback) noexcept;
    SubblockPlanner planner_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<std::byte, AlignedDelete> scratch_;
};

} // namespace subblock
