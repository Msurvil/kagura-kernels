#include "wsf/region_registry.hpp"

#include <limits>

namespace wsf {

RegionRegistry::RegionRegistry(std::size_t capacity)
    : page_bytes_(page_size()), slots_(capacity) {}

std::optional<RegionId> RegionRegistry::add(void* base, std::size_t bytes,
                                            RegionClass kind, std::uint64_t epoch) noexcept {
    const auto index = static_cast<std::size_t>(kind);
    const auto start = reinterpret_cast<std::uintptr_t>(base);
    if (!base || bytes == 0 || index >= class_bytes_.size() || epoch < epoch_ ||
        start % page_bytes_ != 0 || bytes % page_bytes_ != 0 ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - start ||
        bytes > std::numeric_limits<std::size_t>::max() - bytes_) {
        return std::nullopt;
    }

    auto available = capacity();
    for (std::size_t i = 0; i < capacity(); ++i) {
        const auto& slot = slots_[i];
        if (!slot.info.base) {
            if (available == capacity() &&
                slot.generation != std::numeric_limits<std::uint64_t>::max()) {
                available = i;
            }
            continue;
        }
        const auto other = reinterpret_cast<std::uintptr_t>(slot.info.base);
        if (start < other + slot.info.bytes && other < start + bytes) {
            return std::nullopt;
        }
    }
    if (available == capacity()) {
        return std::nullopt;
    }

    auto& slot = slots_[available];
    slot.info = {base, bytes, kind, epoch};
    slot.state = State::Pending;
    ++slot.generation;
    class_bytes_[index] += bytes;
    bytes_ += bytes;
    ++count_;
    epoch_ = epoch;

    RegionId id;
    id.owner_ = this;
    id.slot_ = available;
    id.generation_ = slot.generation;
    return id;
}

bool RegionRegistry::valid(RegionId id) const noexcept {
    return id.owner_ == this && id.slot_ < capacity() && slots_[id.slot_].info.base &&
           slots_[id.slot_].generation == id.generation_;
}

bool RegionRegistry::remove(RegionId id) noexcept {
    if (!valid(id)) {
        return false;
    }
    auto& info = slots_[id.slot_].info;
    if (!is_reclaimable(info.kind)) {
        return false;
    }
    class_bytes_[static_cast<std::size_t>(info.kind)] -= info.bytes;
    bytes_ -= info.bytes;
    --count_;
    info = {};
    return true;
}

bool RegionRegistry::touch(RegionId id, std::uint64_t epoch) noexcept {
    if (!valid(id) || epoch < epoch_) {
        return false;
    }
    auto& slot = slots_[id.slot_];
    slot.info.last_access = epoch;
    slot.state = State::Pending;
    epoch_ = epoch;
    return true;
}

std::optional<RegionInfo> RegionRegistry::get(RegionId id) const noexcept {
    if (!valid(id)) {
        return std::nullopt;
    }
    return slots_[id.slot_].info;
}

std::size_t RegionRegistry::bytes(RegionClass kind) const noexcept {
    const auto index = static_cast<std::size_t>(kind);
    return index < class_bytes_.size() ? class_bytes_[index] : 0;
}

} // namespace wsf
