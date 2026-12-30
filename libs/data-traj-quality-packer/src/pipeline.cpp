#include "traj_packer/pipeline.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace traj_packer {
namespace {

std::size_t checked_window(const Config& config) {
    if (config.window_size > std::vector<Token>{}.max_size() / config.policy.context) {
        throw std::length_error("token window too large");
    }
    return config.window_size;
}

} // namespace

Pipeline::Pipeline(Config config, Sink& sink)
    : config_(config), sink_(sink), scorer_(config.policy),
      planner_(config.policy.context, checked_window(config)),
      input_ids_(config.policy.context), position_ids_(config.policy.context),
      doc_ids_(config.policy.context), loss_mask_(config.policy.context) {
    audit_.context = config.policy.context;
    pending_.reserve(config.window_size);
    lengths_.reserve(config.window_size);
    const auto slots = config.window_size * config.policy.context;
    tokens_.reserve(slots);
    losses_.reserve(slots);
    const auto max_docs = std::min<std::size_t>(
        config.window_size, config.policy.context / config.policy.min_tokens);
    cu_seqlens_.reserve(max_docs + 1);
    documents_.reserve(max_docs);
}

void Pipeline::enter() {
    // Leave the pipeline closed on a callback exception. Replaying a partially
    // emitted window could otherwise send duplicate documents downstream.
    if (state_ != State::ready) throw std::logic_error("pipeline is not ready");
    state_ = State::busy;
}

void Pipeline::push(const Trajectory& trajectory) {
    enter();
    const auto score = scorer_.evaluate(trajectory);
    const auto index = audit_.input_count++;
    if (!score.accepted()) {
        for (std::size_t i = 0; i < reason_names.size(); ++i) {
            if (has_reason(score.reasons, reason_names[i].flag)) ++audit_.reject_histogram[i];
        }
        sink_.rejected(trajectory, score);
    } else {
        const auto ids = trajectory.token_ids;
        pending_.push_back({{trajectory.id, index}, tokens_.size()});
        lengths_.push_back(static_cast<std::uint32_t>(ids.size()));
        tokens_.insert(tokens_.end(), ids.begin(), ids.end());
        for (const auto& turn : trajectory.turns) {
            const auto loss = static_cast<std::uint8_t>(turn.role == Role::assistant);
            losses_.insert(losses_.end(), turn.end - turn.begin, loss);
        }
        ++audit_.accepted_count;
        audit_.accepted_tokens += ids.size();
        sink_.accepted(trajectory, score);
        if (pending_.size() == config_.window_size) flush();
    }
    state_ = State::ready;
}

Audit Pipeline::finish() {
    if (state_ == State::finished) return audit_;
    enter();
    flush();
    state_ = State::finished;
    return audit_;
}

void Pipeline::flush() {
    auto plan = planner_.plan(lengths_);
    while (!plan.empty()) {
        std::size_t count = 1;
        while (count < plan.size() && plan[count].bin == plan.front().bin) ++count;
        emit(plan.first(count));
        plan = plan.subspan(count);
    }
    pending_.clear();
    lengths_.clear();
    tokens_.clear();
    losses_.clear();
}

void Pipeline::emit(std::span<const Placement> placements) {
    documents_.clear();
    cu_seqlens_.clear();
    cu_seqlens_.push_back(0);
    for (const auto& item : placements) {
        const auto& entry = pending_[item.index];
        const auto length = lengths_[item.index];
        const auto start = item.offset;
        const auto end = start + length;
        std::copy_n(tokens_.data() + entry.offset, length, input_ids_.data() + start);
        std::copy_n(losses_.data() + entry.offset, length, loss_mask_.data() + start);
        std::iota(position_ids_.data() + start, position_ids_.data() + end, 0u);
        std::fill_n(doc_ids_.data() + start, length, static_cast<std::int32_t>(documents_.size()));
        documents_.push_back(entry.source);
        cu_seqlens_.push_back(end);
    }
    const auto used = cu_seqlens_.back();
    std::fill(input_ids_.begin() + used, input_ids_.end(), config_.pad_id);
    std::fill(position_ids_.begin() + used, position_ids_.end(), 0u);
    std::fill(doc_ids_.begin() + used, doc_ids_.end(), -1);
    std::fill(loss_mask_.begin() + used, loss_mask_.end(), std::uint8_t{0});
    sink_.packed({input_ids_, position_ids_, doc_ids_, loss_mask_, cu_seqlens_, documents_});
    ++audit_.bin_count;
}

} // namespace traj_packer
