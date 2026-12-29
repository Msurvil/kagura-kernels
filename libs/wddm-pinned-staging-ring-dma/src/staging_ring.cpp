// SPDX-License-Identifier: MIT
#include <wddm/staging_ring.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace wddm {
namespace {

// Ring addresses can be reused while callers still have old fence values.
std::atomic<std::uint64_t> next_owner{1};

std::size_t checked_stride(Config config) {
    if (!config.slots || !config.slot_bytes || !config.max_segments) {
        throw std::invalid_argument("slots, slot_bytes and max_segments must be positive");
    }
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    constexpr auto mask = slot_alignment - 1;
    static_assert((slot_alignment & mask) == 0);
    if (config.slot_bytes > limit - mask) {
        throw std::length_error("slot stride overflow");
    }
    const auto stride = (config.slot_bytes + mask) & ~mask;
    if (config.slots > limit / stride ||
        config.max_segments > limit / config.slots) {
        throw std::length_error("ring allocation size overflow");
    }
    return stride;
}

void check_bounds(std::size_t capacity, std::span<const Chunk> chunks) {
    for (const auto& chunk : chunks) {
        if (chunk.destination_offset > capacity ||
            chunk.source.size() > capacity - chunk.destination_offset) {
            throw std::out_of_range("chunk exceeds destination");
        }
    }
}

} // namespace

void reference_copy(std::span<std::byte> destination, std::span<const Chunk> chunks) {
    check_bounds(destination.size(), chunks);
    for (const auto& chunk : chunks) {
        if (!chunk.source.empty()) {
            std::memcpy(destination.data() + chunk.destination_offset,
                        chunk.source.data(), chunk.source.size());
        }
    }
}

Ring::Ring(std::size_t destination_bytes, Config config)
    : config_(config), destination_bytes_(destination_bytes), stride_(checked_stride(config)),
      segments_(config.slots * config.max_segments),
      owner_(next_owner.fetch_add(1, std::memory_order_relaxed)) {}

std::size_t Ring::pending() const noexcept {
    return static_cast<std::size_t>(stats_.submissions - completed_);
}

const std::byte* Ring::slot_data(std::size_t index) const {
    if (index >= config_.slots) {
        throw std::out_of_range("invalid slot");
    }
    return storage() + index * stride_;
}

void Ring::check_state() const {
    if (failed_) {
        throw std::logic_error("DMA failure, ring can no longer be reused");
    }
}

void Ring::check_fence(Fence fence) const {
    check_state();
    if (fence.owner_ != owner_ || fence.sequence_ > stats_.submissions) {
        throw std::invalid_argument("invalid or foreign fence");
    }
}

void Ring::Cursor::skip_empty() noexcept {
    while (!chunks.empty() && chunks.front().source.empty()) {
        chunks = chunks.subspan(1);
    }
}

Ring::Cursor Ring::validate(std::span<const Chunk> chunks) const {
    check_state();
    check_bounds(destination_bytes_, chunks);
    Cursor cursor{chunks};
    cursor.skip_empty();
    return cursor;
}

// The same walk handles a dry run, graph layout construction and actual packing.
// Adjacency is tested before the segment limit: one more contiguous chunk can
// still extend the very last descriptor.
Ring::Plan Ring::pack(Cursor& cursor, Segment* output, std::byte* data) const {
    Plan plan;
    std::size_t end = 0;
    while (!cursor.chunks.empty() && plan.bytes < config_.slot_bytes) {
        const auto& chunk = cursor.chunks.front();
        const auto offset = chunk.destination_offset + cursor.offset;
        const bool merge = config_.coalesce && plan.count && offset == end;
        if (!merge && plan.count == config_.max_segments) {
            break;
        }

        const auto source = chunk.source.subspan(cursor.offset);
        const auto bytes = (std::min)(source.size(), config_.slot_bytes - plan.bytes);
        if (!merge) {
            if (output) {
                output[plan.count] = {plan.bytes, offset, 0};
            }
            ++plan.count;
        }
        if (output) {
            output[plan.count - 1].bytes += bytes;
        }
        if (data) {
            std::memcpy(data + plan.bytes, source.data(), bytes);
        }
        plan.bytes += bytes;
        end = offset + bytes;
        if (bytes == source.size()) {
            cursor.chunks = cursor.chunks.subspan(1);
            cursor.offset = 0;
            cursor.skip_empty();
        } else {
            cursor.offset += bytes;
        }
    }
    return plan;
}

Ring::Plan Ring::one_slot(Cursor cursor, Segment* output) const {
    const auto plan = pack(cursor, output, nullptr);
    if (!cursor.chunks.empty()) {
        throw std::length_error("batch exceeds one slot");
    }
    return plan;
}

std::vector<Ring::Segment> Ring::single_layout(std::span<const Chunk> chunks) const {
    const auto cursor = validate(chunks);
    std::vector<Segment> result(config_.max_segments);
    result.resize(one_slot(cursor, result.data()).count);
    return result;
}

bool Ring::retire(bool block) {
    assert(pending() != 0);
    const auto slot = static_cast<std::size_t>(completed_ % config_.slots);
    try {
        if (!complete(slot, block)) {
            if (block) {
                throw std::runtime_error("fence did not complete");
            }
            return false;
        }
    } catch (...) {
        failed_ = true;
        throw;
    }
    ++completed_;
    return true;
}

bool Ring::publish(Cursor& cursor, bool block) {
    if (stats_.submissions == (std::numeric_limits<std::uint64_t>::max)()) {
        throw std::overflow_error("fence sequence exhausted");
    }
    // With ordered retirement, the next slot can be busy only when the
    // ring is full. In that case it belongs to the oldest outstanding fence.
    if (pending() == config_.slots && !retire(false)) {
        if (!block) {
            return false;
        }
        ++stats_.stalls;
        retire(true);
    }

    const auto slot = static_cast<std::size_t>(stats_.submissions % config_.slots);
    auto* segments = segments_.data() + slot * config_.max_segments;
    const auto plan = pack(cursor, segments, storage() + slot * stride_);
    assert(plan.bytes && plan.count);
    try {
        enqueue(slot, {segments, plan.count});
    } catch (...) {
        // Some copies may have been queued without a usable completion event.
        // Never allow another write to this storage after an enqueue failure.
        failed_ = true;
        throw;
    }
    ++stats_.submissions;
    stats_.copies += plan.count;
    stats_.bytes += plan.bytes;
    return true;
}

Fence Ring::submit(std::span<const Chunk> chunks) {
    auto cursor = validate(chunks);
    while (!cursor.chunks.empty()) {
        publish(cursor, true);
    }
    return Fence(owner_, stats_.submissions);
}

std::optional<Fence> Ring::try_submit(std::span<const Chunk> chunks) {
    auto cursor = validate(chunks);
    if (!cursor.chunks.empty()) {
        (void)one_slot(cursor, nullptr);
        if (!publish(cursor, false)) {
            return std::nullopt;
        }
    }
    return Fence(owner_, stats_.submissions);
}

bool Ring::ready(Fence fence) {
    check_fence(fence);
    while (completed_ < fence.sequence_) {
        if (!retire(false)) {
            return false;
        }
    }
    return true;
}

void Ring::wait(Fence fence) {
    check_fence(fence);
    while (completed_ < fence.sequence_) {
        retire(true);
    }
}

void Ring::drain() {
    wait(Fence(owner_, stats_.submissions));
}

HostRing::HostRing(std::span<std::byte> destination, Config config)
    : Ring(destination.size(), config), destination_(destination), queued_(config.slots),
      data_(static_cast<std::byte*>(::operator new(storage_bytes(),
                                                   std::align_val_t{slot_alignment}))) {}

HostRing::~HostRing() {
    drain();
    ::operator delete(data_, std::align_val_t{slot_alignment});
}

void HostRing::enqueue(std::size_t slot, std::span<const Segment> segments) {
    assert(queued_[slot].empty());
    queued_[slot] = segments;
}

bool HostRing::complete(std::size_t slot, bool block) {
    if (!block) {
        return false;
    }
    assert(!queued_[slot].empty());
    for (const auto& segment : queued_[slot]) {
        std::memcpy(destination_.data() + segment.destination_offset,
                    slot_data(slot) + segment.source_offset, segment.bytes);
    }
    queued_[slot] = {};
    return true;
}

} // namespace wddm
