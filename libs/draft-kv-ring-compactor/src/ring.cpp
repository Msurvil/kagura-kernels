#include "draft_kv/ring.hpp"
#include "copy.hpp"
#include "slots.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace draft_kv {
namespace {

std::size_t checked_row_bytes(std::size_t window, std::size_t dim, format type,
                              std::size_t k) {
    if (window == 0 || dim == 0 || k == 0 || k > window) {
        throw std::invalid_argument("require W, D > 0 and 1 <= max_draft <= W");
    }
    std::size_t width;
    switch (type) {
    case format::fp16:
    case format::bf16: width = 2; break;
    case format::fp32: width = 4; break;
    default: throw std::invalid_argument("unknown KV format");
    }
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (dim > limit / width || window >= limit - k) {
        throw std::length_error("KV layout overflow");
    }
    const auto bytes = dim * width;
    const auto rows = window + 1 + k;
    if (rows > limit / bytes || rows > limit / sizeof(ring::position)) {
        throw std::length_error("KV slab overflow");
    }
    return bytes;
}

} // namespace

ring::ring(std::size_t window_size, std::size_t head_dim, format type,
           std::size_t max_draft, position first_position)
    : window_(window_size), dim_(head_dim), type_(type),
      bytes_(checked_row_bytes(window_, dim_, type_, max_draft)),
      plan_(max_draft), keys_((window_ + 1 + max_draft) * bytes_),
      values_(keys_.size()), tags_(window_ + 1 + max_draft),
      current_{0, 0, first_position} {}

std::optional<ring::position> ring::pos_of_slot(std::size_t slot) const noexcept {
    // The free interval begins at next. Masking it makes a rewind O(1)
    // even when the rejected tail occupied previously empty slots.
    if (slot >= window_ ||
        detail::distance_to(current_.next, slot, window_) < window_ - current_.size) {
        return std::nullopt;
    }
    return tags_[slot];
}

kv_row ring::row(std::size_t slot) const noexcept {
    if (!pos_of_slot(slot)) {
        return {};
    }
    return {std::span<const std::byte>(keys_.data() + slot * bytes_, bytes_),
            std::span<const std::byte>(values_.data() + slot * bytes_, bytes_)};
}

void ring::copy_slot(std::size_t source, std::size_t destination) noexcept {
    const auto copy = detail::row_copier();
    copy(keys_.data() + destination * bytes_, keys_.data() + source * bytes_, bytes_);
    copy(values_.data() + destination * bytes_, values_.data() + source * bytes_, bytes_);
    tags_[destination] = tags_[source];
}

status ring::append(kv_row input) noexcept {
    if (input.key.size() != bytes_ || input.value.size() != bytes_) {
        return status::invalid_row;
    }
    if (drafting_ && draft_length_ == max_draft()) {
        return status::draft_full;
    }
    if (current_.pos == std::numeric_limits<position>::max()) {
        return status::position_overflow;
    }

    const auto dst = current_.next;
    if (drafting_ && current_.size == window_) {
        // The draft never laps itself. Each live victim has one undo slot.
        copy_slot(dst, window_ + 1 + draft_length_);
    }

    auto* key = keys_.data() + dst * bytes_;
    auto* value = values_.data() + dst * bytes_;
    const auto copy = detail::row_copier();
    // A caller may feed a row view back into its own ring, even with K/V swapped.
    if (input.value.data() == key) {
        copy(keys_.data() + window_ * bytes_, key, bytes_);
        input.value = {keys_.data() + window_ * bytes_, bytes_};
    }
    if (key != input.key.data()) {
        copy(key, input.key.data(), bytes_);
    }
    if (value != input.value.data()) {
        copy(value, input.value.data(), bytes_);
    }
    tags_[dst] = current_.pos++;
    current_.next = detail::advance_slot(dst, 1, window_);
    current_.size = std::min(window_, current_.size + 1);
    if (drafting_) {
        ++draft_length_;
    }
    return status::ok;
}

status ring::begin_draft() noexcept {
    if (drafting_) {
        return status::already_drafting;
    }
    base_ = current_;
    drafting_ = true;
    return status::ok;
}

void ring::finish(std::size_t accepted_length) noexcept {
    // Restore after all moves: a rejected destination can still have been
    // the source of an accepted node. Accepted evictions remain permanent.
    const auto free_at_start = window_ - base_.size;
    for (auto i = std::max(accepted_length, free_at_start); i < draft_length_; ++i) {
        copy_slot(window_ + 1 + i, detail::advance_slot(base_.next, i, window_));
    }
    current_ = {detail::advance_slot(base_.next, accepted_length, window_),
                std::min(window_, base_.size + accepted_length),
                base_.pos + accepted_length};
    draft_length_ = 0;
    drafting_ = false;
}

status ring::rollback(std::size_t accepted_length) noexcept {
    if (!drafting_) {
        return status::not_drafting;
    }
    if (accepted_length > draft_length_) {
        return status::invalid_length;
    }
    finish(accepted_length);
    return status::ok;
}

status ring::compact_accepted_branch(
    std::span<const std::size_t> accepted_slot_indices) noexcept {
    if (!drafting_) {
        return status::not_drafting;
    }
    const auto base_head = base_.next == 0 ? window_ - 1 : base_.next - 1;
    const auto result = plan_.build(window_, base_head, draft_length_, accepted_slot_indices);
    if (result != status::ok) {
        return result;
    }
    for (const auto& move : plan_.moves()) {
        copy_slot(move.source, move.destination);
    }
    for (std::size_t i = 0; i < accepted_slot_indices.size(); ++i) {
        tags_[detail::advance_slot(base_.next, i, window_)] = base_.pos + i;
    }
    finish(accepted_slot_indices.size());
    return status::ok;
}

} // namespace draft_kv
