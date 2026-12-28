// SPDX-License-Identifier: MIT
#include "aps/scheduler.hpp"
#include "detail.hpp"

#include <algorithm>

namespace aps {

ResidentSet::ResidentSet(Shape shape)
    : shape_(detail::checked(shape)),
      present_(detail::product<std::size_t>(shape.num_layers, shape.num_experts)),
      counts_(shape.num_layers) {}

std::size_t ResidentSet::index(Key key) const {
    if (key.layer >= shape_.num_layers || key.expert >= shape_.num_experts) {
        throw std::out_of_range("resident key outside shape");
    }
    return static_cast<std::size_t>(key.layer) * shape_.num_experts + key.expert;
}

bool ResidentSet::contains(Key key) const {
    return present_[index(key)] != 0;
}

void ResidentSet::set(Key key, bool resident) {
    auto& flag = present_[index(key)];
    if (flag == resident) return;
    flag = static_cast<std::uint8_t>(resident);
    if (resident) ++counts_[key.layer];
    else --counts_[key.layer];
}

Expert ResidentSet::count(Layer layer) const {
    return counts_.at(layer);
}

PrefetchScheduler::PrefetchScheduler(Shape shape, std::size_t prefetch_budget_slots)
    : shape_(detail::checked(shape)), budget_(prefetch_budget_slots) {
    if (budget_ > shape.num_experts) {
        throw std::invalid_argument("prefetch budget exceeds expert count");
    }
    slots_.resize(detail::product<std::size_t>(2, budget_));
    pinned_.reserve(budget_);
    cancelled_.reserve(budget_);
    issued_.reserve(budget_);
    demand_.reserve(shape.top_k);
}

void PrefetchScheduler::check_cache(const ResidentSet& resident) const {
    if (resident.shape() != shape_) throw std::invalid_argument("cache shape mismatch");
}

Resolution PrefetchScheduler::begin_layer(Layer layer, Route actual, const ResidentSet& resident) {
    if (active_ || layer != layer_) throw std::logic_error("unexpected layer");
    check_cache(resident);
    shape_.validate_route(layer, actual);
    active_ = true;
    pinned_.clear();
    cancelled_.clear();
    demand_.clear();

    for (auto& slot : std::span(slots_).subspan(read_base_, budget_)) {
        if (!slot.occupied) continue;
        const auto key = slot.ticket.key;
        if (!resident.contains(key) && std::find(actual.begin(), actual.end(), key.expert) != actual.end()) {
            slot.pinned = true;
            pinned_.push_back(slot.ticket);
        } else {
            cancelled_.push_back(slot.ticket);
            slot.occupied = false;
        }
    }
    for (Expert id : actual) {
        if (resident.contains({layer, id})) continue;
        const auto matches = [id](const Ticket& t) { return t.key.expert == id; };
        if (std::none_of(pinned_.begin(), pinned_.end(), matches)) demand_.push_back(id);
    }
    return {pinned_, cancelled_, demand_};
}

std::span<const Ticket> PrefetchScheduler::plan(Route ranked, const ResidentSet& resident) {
    if (!active_) throw std::logic_error("plan outside a layer");
    check_cache(resident);
    issued_.clear();
    if (layer_ + 1 == shape_.num_layers || written_ == budget_) return {};
    for (Expert id : ranked) {
        if (id >= shape_.num_experts) throw std::out_of_range("candidate outside shape");
    }
    const auto base = budget_ - read_base_;
    auto bank = std::span(slots_).subspan(base, budget_);
    for (Expert id : ranked) {
        const Key key{layer_ + 1, id};
        if (resident.contains(key)) continue;
        const auto existing = bank.first(written_);
        const auto matches = [key](const Slot& s) { return s.ticket.key == key; };
        if (std::any_of(existing.begin(), existing.end(), matches)) continue;

        auto& slot = bank[written_];
        slot.ticket = {key, base + written_, slot.ticket.generation + 1};
        slot.occupied = true;
        slot.ready = false;
        slot.pinned = false;
        issued_.push_back(slot.ticket);
        if (++written_ == budget_) break;
    }
    return issued_;
}

bool PrefetchScheduler::complete(const Ticket& ticket) noexcept {
    if (ticket.slot >= slots_.size()) return false;
    auto& slot = slots_[ticket.slot];
    if (!slot.occupied || slot.ticket != ticket || slot.ready) return false;
    slot.ready = true;
    return true;
}

bool PrefetchScheduler::ready(const Ticket& ticket) const noexcept {
    if (ticket.slot >= slots_.size()) return false;
    const auto& slot = slots_[ticket.slot];
    return slot.occupied && slot.ticket == ticket && slot.ready;
}

void PrefetchScheduler::end_layer() {
    if (!active_) throw std::logic_error("no layer to end");
    for (const auto& pin : pinned_) {
        if (!ready(pin)) throw std::logic_error("unfinished pinned transfer");
    }
    for (const auto& pin : pinned_) slots_[pin.slot].occupied = false;
    read_base_ = budget_ - read_base_;
    written_ = 0;
    active_ = false;
    if (++layer_ == shape_.num_layers) layer_ = 0;
}

SlotCounts PrefetchScheduler::counts() const noexcept {
    SlotCounts result;
    for (const auto& slot : slots_) {
        if (!slot.occupied) ++result.free;
        else if (slot.pinned) ++result.pinned;
        else if (slot.ready) ++result.ready;
        else ++result.in_flight;
    }
    return result;
}

} // namespace aps
