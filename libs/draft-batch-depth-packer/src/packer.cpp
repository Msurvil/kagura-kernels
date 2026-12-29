#include "draft_batch/packer.hpp"

#include <algorithm>

namespace draft_batch {

static_assert(max_slots <= (std::numeric_limits<Offset>::max)());
static_assert(max_requests <= no_request);
static_assert(max_slots % graph_buckets.back() == 0);

BatchView VerificationBatch::view(std::size_t slots) const noexcept {
    return {{tokens_.data(), slots},
            {positions_.data(), slots},
            {offsets_.data(), count_ + 1},
            {owners_.data(), slots},
            {writes_.data(), slots}};
}

Status VerificationBatch::pack(std::span<const Request> requests,
                               std::size_t max_verify_tokens) noexcept {
    DepthPlan plan;
    const Status status = BatchDepthBudgeter::plan(requests, max_verify_tokens, plan);
    if (status != Status::ok) {
        return status;
    }

    count_ = requests.size();
    for (const auto bucket : graph_buckets) {
        width_ = bucket;
        if (plan.total_slots <= width_) {
            break;
        }
    }
    graphs_ = (plan.total_slots + width_ - 1) / width_;

    std::size_t slot = 0;
    offsets_[0] = 0;
    for (std::size_t i = 0; i < count_; ++i) {
        const auto& request = requests[i];
        const KvSlot sequence = static_cast<KvSlot>(request.seq_id) << 32;
        for (Position j = 0; j <= plan.depths[i]; ++j) {
            tokens_[slot] = j == 0 ? request.input_token : request.draft_tokens[j - 1];
            positions_[slot] = request.base_pos + j;
            owners_[slot] = static_cast<RequestIndex>(i);
            writes_[slot] = sequence | positions_[slot];
            ++slot;
        }
        offsets_[i + 1] = static_cast<Offset>(slot);
    }
    for (; slot < padded_size(); ++slot) {
        tokens_[slot] = 0;
        positions_[slot] = 0;
        owners_[slot] = no_request;
        writes_[slot] = pad_slot;
    }
    return Status::ok;
}

Status VerificationBatch::unpack_verdicts(std::span<const std::uint8_t> flat_accepted_flags,
                                          std::span<Verdict> output) const noexcept {
    if (count_ == 0) {
        return Status::empty_batch;
    }
    if (flat_accepted_flags.size() != size() && flat_accepted_flags.size() != padded_size()) {
        return Status::invalid_flag_count;
    }
    if (output.size() < count_) {
        return Status::insufficient_output;
    }

    for (std::size_t i = 0; i < count_; ++i) {
        const std::size_t begin = offsets_[i];
        const std::size_t end = offsets_[i + 1];
        std::size_t stop = begin + 1;
        while (stop < end && flat_accepted_flags[stop] != 0) {
            ++stop;
        }
        Verdict verdict{};
        verdict.seq_id = static_cast<SequenceId>(writes_[begin] >> 32);
        verdict.next_pos = positions_[stop - 1] + 1;
        verdict.kv_rollback_len = static_cast<std::uint8_t>(end - stop);
        verdict.committed_count = static_cast<std::uint8_t>(stop - begin);
        std::copy_n(tokens_.data() + begin, stop - begin, verdict.committed_tokens.begin());
        output[i] = verdict;
    }
    return Status::ok;
}

} // namespace draft_batch
