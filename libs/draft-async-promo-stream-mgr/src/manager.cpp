#include "draft_promo/manager.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace draft_promo {

PromotionManager::PromotionManager(StreamEventBackend& backend, Config config)
    : backend_(backend), config_(config) {
    if (!config.layers || !config.slots_per_layer || !config.max_promos_per_round ||
        !config.max_reads_per_slot) {
        throw std::invalid_argument("layer, slot, promotion and read limits must be positive");
    }
    if (config.layers > slots_.max_size() / config.slots_per_layer) {
        throw std::length_error("too many slots");
    }
    const auto count = base(config.layers);
    if (count > reads_.max_size() / config.max_reads_per_slot) {
        throw std::length_error("too many compute fences");
    }
    slots_.resize(count);
    reads_.resize(count * config.max_reads_per_slot);
    used_.resize(config.layers);
}

PromotionManager::~PromotionManager() {
    flush_and_drain();
}

std::size_t PromotionManager::base(std::uint32_t layer) const noexcept {
    return static_cast<std::size_t>(layer) * config_.slots_per_layer;
}

bool PromotionManager::begin_round(std::uint64_t epoch) noexcept {
    if (epoch <= round_) {
        return false;
    }
    poll(); // Credit completions already visible at the end of the outgoing round.
    round_ = epoch;
    std::fill(used_.begin(), used_.end(), 0u);
    return true;
}

std::optional<std::uint32_t> PromotionManager::promotions_used(std::uint32_t layer) const noexcept {
    if (layer >= config_.layers) {
        return std::nullopt;
    }
    return used_[layer];
}

void PromotionManager::refresh(std::size_t index) noexcept {
    auto& slot = slots_[index];
    auto& info = slot.info;
    if (info.state == SlotState::Promoting) {
        if (backend_.completed(Stream::Transfer) >= slot.transfer) {
            info.ready_round = round_;
            info.state = SlotState::Ready;
        }
    } else if (info.readers != 0) {
        const auto done = backend_.completed(Stream::Compute);
        const auto capacity = config_.max_reads_per_slot;
        while (info.readers && reads_[index * capacity + slot.head] <= done) {
            slot.head = (slot.head + 1) % capacity;
            --info.readers;
        }
        if (!info.readers) {
            if (info.state == SlotState::EvictPending) {
                slot = {};
            } else {
                info.state = SlotState::Ready;
            }
        }
    }
}

void PromotionManager::poll() noexcept {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        refresh(i);
    }
}

std::optional<SlotInfo> PromotionManager::inspect(std::uint32_t layer, std::uint32_t slot) noexcept {
    if (layer >= config_.layers || slot >= config_.slots_per_layer) {
        return std::nullopt;
    }
    const auto index = base(layer) + slot;
    refresh(index);
    return slots_[index].info;
}

std::uint32_t PromotionManager::find(std::uint32_t layer, std::uint32_t expert) noexcept {
    const auto start = base(layer);
    for (std::uint32_t i = 0; i < config_.slots_per_layer; ++i) {
        const auto& info = slots_[start + i].info;
        if (info.state != SlotState::Empty && info.expert == expert) {
            refresh(start + i);
            return info.state == SlotState::Empty ? Result::no_slot : i;
        }
    }
    return Result::no_slot;
}

bool PromotionManager::eligible(const SlotInfo& info) const noexcept {
    return round_ - info.ready_round >= config_.min_residency_rounds;
}

Result PromotionManager::try_promote(std::uint32_t layer, std::uint32_t expert, Work copy) noexcept {
    if (layer >= config_.layers) {
        return {Status::InvalidLayer};
    }
    if (!copy.callback) {
        return {Status::InvalidWork};
    }
    const auto start = base(layer);
    auto empty = Result::no_slot;
    auto victim = Result::no_slot;
    bool cooling = false;
    for (std::uint32_t i = 0; i < config_.slots_per_layer; ++i) {
        refresh(start + i);
        const auto& info = slots_[start + i].info;
        if (info.state == SlotState::Empty) {
            if (empty == Result::no_slot) {
                empty = i;
            }
        } else if (info.expert == expert) {
            return {info.state == SlotState::EvictPending ? Status::EvictPending
                                                         : Status::AlreadyPresent, i};
        } else if (info.state == SlotState::Ready) {
            if (!eligible(info)) {
                cooling = true;
            } else if (victim == Result::no_slot ||
                       info.ready_round < slots_[start + victim].info.ready_round) {
                victim = i;
            }
        }
    }
    if (used_[layer] == config_.max_promos_per_round) {
        return {Status::BudgetExhausted};
    }
    const auto target = empty != Result::no_slot ? empty : victim;
    if (target == Result::no_slot) {
        return {cooling ? Status::CoolingDown : Status::Busy};
    }

    // Only commit the replacement and spend budget if the stream accepted it.
    const auto fence = backend_.try_submit(Stream::Transfer, {{layer, target, expert, round_}, copy});
    if (!fence) {
        return {Status::BackendRejected};
    }
    slots_[start + target] = {{SlotState::Promoting, expert}, fence.sequence, 0};
    ++used_[layer];
    last_transfer_ = fence;
    return {Status::Submitted, target, fence};
}

Result PromotionManager::try_read(std::uint32_t layer, std::uint32_t expert, Work compute) noexcept {
    if (layer >= config_.layers) {
        return {Status::InvalidLayer};
    }
    if (!compute.callback) {
        return {Status::InvalidWork};
    }
    const auto target = find(layer, expert);
    if (target == Result::no_slot) {
        return {Status::NotFound};
    }
    const auto index = base(layer) + target;
    auto& slot = slots_[index];
    auto& info = slot.info;
    if (info.state == SlotState::Promoting) {
        return {Status::NotReady, target};
    }
    if (info.state == SlotState::EvictPending) {
        return {Status::EvictPending, target};
    }
    const auto capacity = config_.max_reads_per_slot;
    if (info.readers == capacity) {
        return {Status::ReadLimit, target};
    }
    const auto fence = backend_.try_submit(Stream::Compute, {{layer, target, expert, round_}, compute});
    if (!fence) {
        return {Status::BackendRejected};
    }
    const auto tail = (static_cast<std::uint64_t>(slot.head) + info.readers) % capacity;
    reads_[index * capacity + tail] = fence.sequence;
    ++info.readers;
    info.state = SlotState::Reading;
    last_compute_ = fence;
    return {Status::Submitted, target, fence};
}

Status PromotionManager::evict(std::uint32_t layer, std::uint32_t expert) noexcept {
    if (layer >= config_.layers) {
        return Status::InvalidLayer;
    }
    const auto target = find(layer, expert);
    if (target == Result::no_slot) {
        return Status::NotFound;
    }
    auto& slot = slots_[base(layer) + target];
    if (slot.info.state == SlotState::Promoting) {
        return Status::NotReady;
    }
    if (!eligible(slot.info)) {
        return Status::CoolingDown;
    }
    if (slot.info.readers) {
        slot.info.state = SlotState::EvictPending;
        return Status::EvictPending;
    }
    slot = {};
    return Status::Evicted;
}

void PromotionManager::flush_and_drain() noexcept {
    // Each fence covers the entire prefix of its stream, including retired slots.
    if ((last_transfer_ && !backend_.wait(last_transfer_)) ||
        (last_compute_ && !backend_.wait(last_compute_))) {
        std::terminate(); // A backend must honor every fence it issued.
    }
    last_transfer_ = {};
    last_compute_ = {};
    round_ = 0;
    std::fill(slots_.begin(), slots_.end(), Slot{});
    std::fill(used_.begin(), used_.end(), 0u);
}

} // namespace draft_promo
