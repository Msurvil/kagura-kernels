#include <ngram/ring.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ngram {

struct TwoLayerPrefetchRing::Slot {
    detail::Fence fence;
    Event pending;
    SlotInfo info;
    std::optional<Tick> demand;
};

double RingMetrics::hit_rate() const noexcept {
    return consumptions ? static_cast<double>(prefetch_hits) / static_cast<double>(consumptions) : 0.0;
}

double RingMetrics::stall_fraction() const noexcept {
    return elapsed_cycles ? static_cast<double>(stall_cycles) / static_cast<double>(elapsed_cycles) : 0.0;
}

TwoLayerPrefetchRing::TwoLayerPrefetchRing(SyncBackend& backend, std::size_t depth,
                                           std::size_t bytes_per_slot)
    : backend_(backend), depth_(depth), bytes_(bytes_per_slot) {
    if (depth < 3 || !bytes_) {
        throw std::invalid_argument("need at least three slots and nonzero buffer size");
    }
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (depth > limit / sizeof(Slot) || bytes_ > limit / 2 / depth) {
        throw std::length_error("ring size exceeds addressable storage");
    }
    slots_ = std::make_unique<Slot[]>(depth_);
    buffers_ = std::make_unique_for_overwrite<std::byte[]>(2 * depth_ * bytes_);
    start_ = sampled_ = backend_.now();
}

TwoLayerPrefetchRing::~TwoLayerPrefetchRing() = default;

std::span<std::byte> TwoLayerPrefetchRing::host(std::size_t index) noexcept {
    return {buffers_.get() + index * bytes_, bytes_};
}

std::span<std::byte> TwoLayerPrefetchRing::device(std::size_t index) noexcept {
    return {buffers_.get() + (depth_ + index) * bytes_, bytes_};
}

template<class Completion>
Completion TwoLayerPrefetchRing::arm(Slot& slot, SlotState state) {
    auto& f = slot.fence;
    const auto ticket = f.phase.load(std::memory_order_relaxed) + 1;
    f.scheduled = false;
    f.phase.store(ticket, std::memory_order_release);
    Completion event(backend_, f, ticket);
    slot.pending = event;
    slot.info.state = state;
    return event;
}

TwoLayerPrefetchRing::Slot* TwoLayerPrefetchRing::find(Layer layer) noexcept {
    for (std::size_t i = 0; i < depth_; ++i) {
        auto& slot = slots_[i];
        if (slot.info.state != SlotState::Free && !slot.info.discarding && slot.info.layer == layer) {
            return &slot;
        }
    }
    return nullptr;
}

void TwoLayerPrefetchRing::release(Slot& slot) noexcept {
    slot.info = {};
    slot.demand.reset();
    --metrics_.occupied;
}

Tick TwoLayerPrefetchRing::refresh() noexcept {
    const auto now = backend_.now();
    occupied_cycles_ += static_cast<double>(now - sampled_) * static_cast<double>(metrics_.occupied);
    sampled_ = now;

    for (std::size_t i = 0; i < depth_; ++i) {
        auto& slot = slots_[i];
        auto& state = slot.info.state;
        if (state == SlotState::Free || state == SlotState::ReadDone || state == SlotState::Ready) {
            continue;
        }
        if (!slot.pending.ready()) {
            continue;
        }
        if (slot.info.discarding || state == SlotState::Consuming) {
            release(slot);
        } else {
            state = state == SlotState::Reading ? SlotState::ReadDone : SlotState::Ready;
        }
    }
    return now;
}

std::optional<ReadWork> TwoLayerPrefetchRing::try_read(Layer layer) {
    std::lock_guard lock(mutex_);
    refresh();
    if (metrics_.occupied == depth_ || find(layer)) {
        return std::nullopt;
    }
    for (std::size_t n = 0; n < depth_; ++n) {
        const auto i = cursor_;
        cursor_ = (cursor_ + 1) % depth_;
        auto& slot = slots_[i];
        if (slot.info.state != SlotState::Free) {
            continue;
        }
        // Reserve enough timeline values for every remaining phase up front.
        if (slot.fence.phase.load(std::memory_order_relaxed) >
            std::numeric_limits<std::uint64_t>::max() - 6) {
            throw std::overflow_error("slot timeline exhausted");
        }
        slot.info.layer = layer;
        ++metrics_.occupied;
        metrics_.peak_occupied = std::max(metrics_.peak_occupied, metrics_.occupied);
        return ReadWork{layer, i, host(i), arm<HostIoEvent>(slot, SlotState::Reading)};
    }
    return std::nullopt;
}

std::optional<StageWork> TwoLayerPrefetchRing::try_stage(Layer layer) {
    std::lock_guard lock(mutex_);
    refresh();
    auto* slot = find(layer);
    if (!slot || slot->info.state != SlotState::ReadDone) {
        return std::nullopt;
    }
    const auto i = static_cast<std::size_t>(slot - slots_.get());
    return StageWork{layer, i, host(i), device(i), arm<DeviceStageEvent>(*slot, SlotState::Staging)};
}

std::optional<ComputeWork> TwoLayerPrefetchRing::try_consume(Layer layer) {
    std::lock_guard lock(mutex_);
    const auto now = refresh();
    auto* slot = find(layer);
    if (!slot || slot->info.state == SlotState::Consuming) {
        return std::nullopt;
    }
    if (slot->info.state != SlotState::Ready) {
        if (!slot->demand) {
            slot->demand = now;
        }
        return std::nullopt;
    }

    ++metrics_.consumptions;
    if (!slot->demand) {
        ++metrics_.prefetch_hits;
    } else {
        const auto waited = now - *slot->demand;
        metrics_.stall_cycles += std::min(waited, std::numeric_limits<Tick>::max() - metrics_.stall_cycles);
    }
    const auto i = static_cast<std::size_t>(slot - slots_.get());
    return ComputeWork{layer, i, device(i), arm<ComputeDoneEvent>(*slot, SlotState::Consuming)};
}

std::size_t TwoLayerPrefetchRing::invalidate(Layer first, Layer last) {
    std::lock_guard lock(mutex_);
    refresh();
    std::size_t count = 0;
    for (std::size_t i = 0; i < depth_; ++i) {
        auto& slot = slots_[i];
        auto& info = slot.info;
        if (info.state == SlotState::Free || info.discarding || info.layer < first || info.layer > last) {
            continue;
        }
        ++count;
        if (info.state == SlotState::ReadDone || info.state == SlotState::Ready) {
            release(slot);
        } else {
            info.discarding = true;
        }
    }
    metrics_.discarded += count;
    return count;
}

bool TwoLayerPrefetchRing::discard(Layer layer) {
    return invalidate(layer, layer) != 0;
}

std::size_t TwoLayerPrefetchRing::skip_to(Layer first_kept) {
    return first_kept > 0 ? invalidate(0, first_kept - 1) : 0;
}

std::size_t TwoLayerPrefetchRing::flush() {
    return invalidate(0, std::numeric_limits<Layer>::max());
}

void TwoLayerPrefetchRing::poll() {
    std::lock_guard lock(mutex_);
    refresh();
}

SlotInfo TwoLayerPrefetchRing::slot(std::size_t index) {
    if (index >= depth_) {
        throw std::out_of_range("slot index");
    }
    std::lock_guard lock(mutex_);
    refresh();
    return slots_[index].info;
}

RingMetrics TwoLayerPrefetchRing::metrics() {
    std::lock_guard lock(mutex_);
    const auto elapsed = refresh() - start_;
    auto result = metrics_;
    result.elapsed_cycles = elapsed;
    if (elapsed) {
        result.buffer_utilization = occupied_cycles_ / static_cast<double>(depth_) /
                                    static_cast<double>(elapsed);
    }
    return result;
}

void TwoLayerPrefetchRing::reset_metrics() {
    std::lock_guard lock(mutex_);
    const auto now = refresh();
    if (metrics_.occupied) {
        throw std::logic_error("metrics reset requires an empty ring");
    }
    start_ = now;
    metrics_ = {};
    occupied_cycles_ = 0;
}

} // namespace ngram
