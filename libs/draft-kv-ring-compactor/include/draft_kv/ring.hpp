#pragma once

#include "draft_kv/plan.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace draft_kv {

enum class format { fp16, bf16, fp32 };

struct kv_row {
    // Each span holds D contiguous elements in the ring's storage format.
    std::span<const std::byte> key;
    std::span<const std::byte> value;
};

[[nodiscard]] bool avx2_enabled() noexcept;

class ring {
public:
    using position = std::uint64_t;

    ring(std::size_t window_size, std::size_t head_dim, format type,
         std::size_t max_draft, position first_position = 0);
    ring(const ring&) = delete;
    ring& operator=(const ring&) = delete;

    [[nodiscard]] std::size_t window_size() const noexcept { return window_; }
    [[nodiscard]] std::size_t head_dim() const noexcept { return dim_; }
    [[nodiscard]] format storage_format() const noexcept { return type_; }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t max_draft() const noexcept { return plan_.capacity(); }
    [[nodiscard]] std::size_t size() const noexcept { return current_.size; }
    [[nodiscard]] std::size_t next_slot() const noexcept { return current_.next; }
    [[nodiscard]] position next_position() const noexcept { return current_.pos; }
    [[nodiscard]] bool drafting() const noexcept { return drafting_; }
    [[nodiscard]] std::size_t draft_length() const noexcept { return draft_length_; }

    // Inactive and out-of-range slots return nullopt and empty spans.
    // Views borrow the slabs and may change on the next mutation.
    [[nodiscard]] std::optional<position> pos_of_slot(std::size_t slot) const noexcept;
    [[nodiscard]] kv_row row(std::size_t slot) const noexcept;

    // During a draft, append assigns provisional positions in append order.
    // Input may be external storage or complete rows returned by row().
    [[nodiscard]] status append(kv_row input) noexcept;
    [[nodiscard]] status begin_draft() noexcept;

    // End a draft by keeping its prefix or a sequence of physical slots.
    // A failed operation leaves the draft intact for a retry.
    [[nodiscard]] status rollback(std::size_t accepted_length) noexcept;
    [[nodiscard]] status compact_accepted_branch(
        std::span<const std::size_t> accepted_slot_indices) noexcept;

private:
    struct cursor {
        std::size_t next;
        std::size_t size;
        position pos;
    };

    void copy_slot(std::size_t source, std::size_t destination) noexcept;
    void finish(std::size_t accepted_length) noexcept;

    std::size_t window_;
    std::size_t dim_;
    format type_;
    std::size_t bytes_;
    branch_plan plan_;
    std::vector<std::byte> keys_;
    std::vector<std::byte> values_;
    std::vector<position> tags_;
    cursor current_;
    cursor base_{};
    std::size_t draft_length_ = 0;
    bool drafting_ = false;
};

} // namespace draft_kv
