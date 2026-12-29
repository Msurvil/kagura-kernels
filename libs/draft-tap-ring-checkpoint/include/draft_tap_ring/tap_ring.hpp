#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace draft_tap {

using quantized_word = std::uint16_t;
using fp16_bits = std::uint16_t;
using bf16_bits = std::uint16_t;

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;
std::uint32_t crc32c(std::span<const quantized_word> words) noexcept;

class TapRing final {
public:
    TapRing(std::size_t capacity, std::size_t num_taps, std::size_t hidden_dim);

    TapRing(const TapRing&) = delete;
    TapRing& operator=(const TapRing&) = delete;
    TapRing(TapRing&&) noexcept = default;
    TapRing& operator=(TapRing&&) noexcept = default;
    ~TapRing() = default;

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t num_taps() const noexcept { return num_taps_; }
    std::size_t hidden_dim() const noexcept { return hidden_dim_; }
    std::size_t frame_width() const noexcept { return frame_width_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    bool full() const noexcept { return size_ == capacity_; }

    void push(std::span<const quantized_word> frame);
    void push_frame(std::span<const quantized_word> frame) { push(frame); }
    void rewind(std::size_t rejected_count);
    void clear() noexcept;

    // The returned span contains count complete frames in oldest-to-newest order.
    // It remains valid until the next mutation of this ring.
    std::span<const quantized_word> latest(std::size_t count) const;
    std::span<const quantized_word> latest_frames(std::size_t count) const { return latest(count); }
    std::span<const quantized_word> read_latest(std::size_t count) const { return latest(count); }
    std::span<const quantized_word> frame_at(std::size_t oldest_index) const;

private:
    std::size_t capacity_;
    std::size_t num_taps_;
    std::size_t hidden_dim_;
    std::size_t frame_width_;
    std::size_t next_slot_ = 0;
    std::size_t size_ = 0;
    std::vector<quantized_word> storage_;
};

class TapRingCheckpoint final {
public:
    TapRingCheckpoint(std::size_t capacity,
                      std::size_t num_taps,
                      std::size_t hidden_dim,
                      std::size_t checkpoint_byte_budget = 64U * 1024U * 1024U);

    TapRingCheckpoint(const TapRingCheckpoint&) = delete;
    TapRingCheckpoint& operator=(const TapRingCheckpoint&) = delete;
    TapRingCheckpoint(TapRingCheckpoint&&) noexcept;
    TapRingCheckpoint& operator=(TapRingCheckpoint&&) noexcept;
    ~TapRingCheckpoint();

    std::size_t capacity() const noexcept;
    std::size_t num_taps() const noexcept;
    std::size_t hidden_dim() const noexcept;
    std::size_t frame_width() const noexcept;
    std::size_t size() const noexcept;
    bool empty() const noexcept;
    bool full() const noexcept;
    std::size_t checkpoint_byte_budget() const noexcept;
    std::size_t checkpoint_bytes() const noexcept;
    std::size_t checkpoint_count() const noexcept;

    void push(std::span<const quantized_word> frame);
    void push_frame(std::span<const quantized_word> frame) { push(frame); }
    void rewind(std::size_t rejected_count);
    void clear();
    std::span<const quantized_word> latest(std::size_t count) const;
    std::span<const quantized_word> latest_frames(std::size_t count) const { return latest(count); }
    std::span<const quantized_word> read_latest(std::size_t count) const { return latest(count); }

    // A checkpoint is relative to the most recently created or restored turn.
    // Creating a checkpoint makes that turn the parent for subsequent deltas.
    void create_checkpoint(std::uint64_t turn_id);
    void restore_checkpoint(std::uint64_t turn_id);
    bool has_checkpoint(std::uint64_t turn_id) const noexcept;
    std::size_t checkpoint_delta_frames(std::uint64_t turn_id) const;
    std::size_t checkpoint_delta_bytes(std::uint64_t turn_id) const;
    std::uint32_t checkpoint_frame_crc32c(std::uint64_t turn_id, std::size_t delta_index) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace draft_tap

namespace draft_tap_ring = draft_tap;
