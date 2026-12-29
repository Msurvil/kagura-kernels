// SPDX-License-Identifier: MIT
#include "subblock/pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace subblock {

SubblockPlanner::SubblockPlanner(std::size_t chunk_bytes, std::size_t queue_depth)
    : chunk_bytes_(chunk_bytes), queue_depth_(queue_depth) {
    // An unaligned start can require one more physical sector. Keep even
    // the largest operation representable as a Win32 DWORD.
    if (!chunk_bytes || chunk_bytes % sector_bytes ||
        chunk_bytes > std::numeric_limits<std::uint32_t>::max() - sector_bytes ||
        !queue_depth || queue_depth > SIZE_MAX / (chunk_bytes + sector_bytes)) {
        throw std::invalid_argument("invalid chunk size or queue depth");
    }
}

std::size_t SubblockPlanner::chunk_count(std::size_t bytes) const noexcept {
    return bytes / chunk_bytes_ + (bytes % chunk_bytes_ != 0);
}

bool SubblockPlanner::valid(LogicalSpan request) const noexcept {
    constexpr auto limit = std::uint64_t{1} << 63;
    return request.file_offset < limit && request.byte_len <= limit - request.file_offset;
}

std::optional<Subblock> SubblockPlanner::plan(LogicalSpan request,
                                              std::size_t chunk_idx) const noexcept {
    if (!valid(request) || chunk_idx >= chunk_count(request.byte_len)) {
        return std::nullopt;
    }
    const auto dst = chunk_idx * chunk_bytes_;
    const auto bytes = std::min(chunk_bytes_, request.byte_len - dst);
    const auto offset = request.file_offset + dst;
    const auto prefix = static_cast<std::size_t>(offset % sector_bytes);
    const auto physical = ((prefix + bytes + sector_bytes - 1) / sector_bytes) * sector_bytes;
    return Subblock{{request.logical_req_id, chunk_idx, dst, bytes},
                    offset - prefix, physical, prefix};
}

ReadEngine::ReadEngine(std::size_t capacity) : capacity_(capacity) {
    if (!capacity) {
        throw std::invalid_argument("read engine needs at least one slot");
    }
}

struct StreamPipeline::Slot {
    Request* request = nullptr;
    Subblock block{};
    std::byte* buffer = nullptr;
};

void StreamPipeline::AlignedDelete::operator()(std::byte* ptr) const noexcept {
    ::operator delete(ptr, std::align_val_t{sector_bytes});
}

StreamPipeline::StreamPipeline(SubblockPlanner planner)
    : planner_(planner), slots_(std::make_unique<Slot[]>(planner.queue_depth())),
      scratch_(static_cast<std::byte*>(::operator new(
          planner.queue_depth() * (planner.chunk_bytes() + sector_bytes),
          std::align_val_t{sector_bytes}))) {}

StreamPipeline::~StreamPipeline() = default;

bool StreamPipeline::drive(ReadEngine& engine, std::span<Request> requests,
                           Order order, void* context, Callback on_ready) noexcept {
    const auto depth = std::min(planner_.queue_depth(), engine.capacity());
    std::size_t active = 0;
    std::size_t cursor = 0;

    for (auto& request : requests) {
        request.result = {};
        request.submitted_ = 0;
        if (!planner_.valid(request.span())) {
            request.result.status = Status::invalid_range;
        }
    }

    auto running = [](Request& request) noexcept {
        if (request.result.status != Status::success) {
            return false;
        }
        if (request.cancellation.stop_requested()) {
            request.result.status = Status::cancelled;
            return false;
        }
        return true;
    };

    auto finish = [&](Completion done) noexcept {
        assert(done.slot < depth && slots_[done.slot].request);
        auto& slot = slots_[done.slot];
        auto& request = *std::exchange(slot.request, nullptr);
        --active;
        if (!running(request)) {
            return;  // Drain without publishing more events after failure or cancellation.
        }

        const auto& block = slot.block;
        auto& result = request.result;
        if (done.native_error || done.transferred < block.prefix_bytes + block.byte_len) {
            result.status = done.native_error ? Status::io_error : Status::short_read;
            result.native_error = done.native_error;
            result.failed_chunk = block.chunk_idx;
            return;
        }

        auto* dst = request.destination.data() + block.dst_offset;
        if (slot.buffer != dst) {
            std::memcpy(dst, slot.buffer + block.prefix_bytes, block.byte_len);
        }

        auto emit = [&](Chunk chunk) noexcept {
            ++result.chunks_ready;
            result.bytes_ready += chunk.byte_len;
            on_ready(context, {chunk, request.destination.subspan(chunk.dst_offset, chunk.byte_len)});
        };
        if (order == Order::eager) {
            emit(block);
        } else if (block.chunk_idx == result.chunks_ready) {
            // Submission is monotonic per request. Every earlier index than
            // the first outstanding read is now complete in the destination.
            // This implicit reorder buffer needs only O(depth) metadata.
            auto end = request.submitted_;
            for (std::size_t i = 0; i < depth; ++i) {
                if (slots_[i].request == &request) {
                    end = std::min(end, slots_[i].block.chunk_idx);
                }
            }
            emit(block);
            while (result.chunks_ready < end && running(request)) {
                emit(*planner_.plan(request.span(), result.chunks_ready));
            }
        }
    };

    for (;;) {
        // Round-robin across requests, refilling a slot after each completion.
        std::size_t skipped = 0;
        while (active < depth && skipped < requests.size()) {
            auto& request = requests[cursor];
            cursor = (cursor + 1 == requests.size()) ? 0 : cursor + 1;
            if (request.submitted_ == planner_.chunk_count(request.destination.size()) ||
                !running(request)) {
                ++skipped;
                continue;
            }
            skipped = 0;
            std::size_t index = 0;
            while (slots_[index].request) {
                ++index;
            }
            auto& slot = slots_[index];
            slot.request = &request;
            slot.block = *planner_.plan(request.span(), request.submitted_++);
            const auto& block = slot.block;
            auto* dst = request.destination.data() + block.dst_offset;
            const bool direct = block.read_bytes == block.byte_len &&
                                reinterpret_cast<std::uintptr_t>(dst) % sector_bytes == 0;
            slot.buffer = direct ? dst : scratch_.get() + index * (planner_.chunk_bytes() + sector_bytes);
            ++active;
            if (auto done = engine.submit({index, block, {slot.buffer, block.read_bytes}})) {
                finish(*done);
            }
        }
        if (!active) {
            break;
        }
        finish(engine.wait());
    }
    return std::all_of(requests.begin(), requests.end(), [](const Request& request) {
        return request.result.status == Status::success;
    });
}

} // namespace subblock
