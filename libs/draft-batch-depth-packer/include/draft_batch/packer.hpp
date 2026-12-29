#pragma once

#include "draft_batch/budget.hpp"

#include <limits>

namespace draft_batch {

using KvSlot = std::uint64_t;
using Offset = std::uint16_t;
using RequestIndex = std::uint8_t;
inline constexpr KvSlot pad_slot = (std::numeric_limits<KvSlot>::max)();
inline constexpr RequestIndex no_request = (std::numeric_limits<RequestIndex>::max)();
inline constexpr std::array<std::size_t, 5> graph_buckets{4, 8, 16, 32, 64};

struct BatchView {
    std::span<const Token> flat_tokens;
    std::span<const Position> flat_pos;
    std::span<const Offset> req_offsets;
    std::span<const RequestIndex> slot_to_req;
    std::span<const KvSlot> kv_write_slots;
};

struct Verdict {
    SequenceId seq_id{};
    Position next_pos{};
    std::uint8_t kv_rollback_len{};
    std::uint8_t committed_count{};
    std::array<Token, max_depth + 1> committed_tokens{};
};

class VerificationBatch {
public:
    // Copies all live data. A failed pack preserves the preceding batch.
    [[nodiscard]] Status pack(std::span<const Request> requests,
                              std::size_t max_verify_tokens = max_slots) noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return offsets_[count_]; }
    [[nodiscard]] std::size_t request_count() const noexcept { return count_; }
    [[nodiscard]] std::size_t pad_to() const noexcept { return width_; }
    [[nodiscard]] std::size_t graph_count() const noexcept { return graphs_; }
    [[nodiscard]] std::size_t padded_size() const noexcept { return width_ * graphs_; }

    // Views borrow this batch until the next successful pack.
    [[nodiscard]] BatchView live() const noexcept { return view(size()); }
    [[nodiscard]] BatchView padded() const noexcept { return view(padded_size()); }

    // One byte per live or padded slot. The input is unconditional. Accept
    // successive nonzero draft flags up to the first rejection per request.
    [[nodiscard]] Status unpack_verdicts(std::span<const std::uint8_t> flat_accepted_flags,
                                         std::span<Verdict> output) const noexcept;

private:
    [[nodiscard]] BatchView view(std::size_t slots) const noexcept;

    std::array<Token, max_slots> tokens_{};
    std::array<Position, max_slots> positions_{};
    std::array<Offset, max_requests + 1> offsets_{};
    std::array<RequestIndex, max_slots> owners_{};
    std::array<KvSlot, max_slots> writes_{};
    std::size_t count_{};
    std::size_t width_{};
    std::size_t graphs_{};
};

} // namespace draft_batch
