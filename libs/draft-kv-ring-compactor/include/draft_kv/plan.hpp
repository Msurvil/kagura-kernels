#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace draft_kv {

enum class status {
    ok,
    already_drafting,
    not_drafting,
    draft_full,
    invalid_row,
    position_overflow,
    invalid_layout,
    invalid_length,
    invalid_slot,
    duplicate_slot
};

// Physical slots [0, W) refer to the ring. Slot W is a single scratch KV pair.
struct slot_move {
    std::size_t source;
    std::size_t destination;
};

class branch_plan {
public:
    explicit branch_plan(std::size_t max_draft);
    branch_plan(const branch_plan&) = delete;
    branch_plan& operator=(const branch_plan&) = delete;

    // base_head is the slot immediately before the first draft write.
    // accepted contains unique physical draft slots in final sequence order.
    [[nodiscard]] status build(std::size_t window_size, std::size_t base_head,
                               std::size_t draft_length,
                               std::span<const std::size_t> accepted) noexcept;

    [[nodiscard]] std::size_t capacity() const noexcept { return source_.size(); }

    // Valid until the next build. A failed build leaves an empty plan.
    [[nodiscard]] std::span<const slot_move> moves() const noexcept {
        return std::span<const slot_move>(moves_).first(count_);
    }

private:
    std::vector<std::size_t> source_;
    std::vector<unsigned char> used_;
    std::vector<slot_move> moves_;
    std::size_t count_ = 0;
};

} // namespace draft_kv
