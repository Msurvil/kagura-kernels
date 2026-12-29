#include "prefill_io/wave_scheduler.hpp"

#include <algorithm>
#include <limits>

namespace prefill_io {
namespace {

// Compare reciprocal densities (bytes per token) exactly, even if the
// ordinary cross products would need 96 bits. Both token counts are positive.
bool higher_density(const Expert& a, const Expert& b, bool earlier_id) noexcept {
    if (a.bytes == b.bytes) {
        return a.tok_cnt == b.tok_cnt ? earlier_id : a.tok_cnt > b.tok_cnt;
    }
    auto left = a.bytes;
    auto right = b.bytes;
    if ((left | right) > std::numeric_limits<std::uint32_t>::max()) {
        const auto aq = left / a.tok_cnt;
        const auto bq = right / b.tok_cnt;
        if (aq != bq) {
            return aq < bq;
        }
        left %= a.tok_cnt;
        right %= b.tok_cnt;
    }
    left *= b.tok_cnt;
    right *= a.tok_cnt;
    return left == right ? earlier_id : left < right;
}

} // namespace

WaveScheduler::WaveScheduler(std::size_t max_experts)
    : experts_(max_experts), order_(max_experts), waves_(max_experts) {}

Status WaveScheduler::plan(std::span<const Expert> layer, Limits limits) noexcept {
    layer_size_ = active_ = vram_count_ = cold_begin_ = wave_count_ = 0;
    limits_ = {};
    if (layer.size() > experts_.size()) {
        return status_ = Status::CapacityExceeded;
    }

    std::size_t vram_count = 0;
    std::size_t ram_count = 0;
    for (const auto& expert : layer) {
        if (expert.tok_cnt == 0) {
            continue;
        }
        if (expert.bytes == 0) {
            return status_ = Status::EmptyFootprint;
        }
        switch (classify(expert)) {
        case Residency::VramResident:
            ++vram_count;
            break;
        case Residency::RamResident:
            ++ram_count;
            break;
        case Residency::StorageCold:
            if (limits.max_qd == 0) {
                return status_ = Status::NoReadSlots;
            }
            if (expert.bytes > limits.max_staging_bytes) {
                return status_ = Status::StagingTooSmall;
            }
            break;
        }
    }

    layer_size_ = layer.size();
    limits_ = limits;
    vram_count_ = vram_count;
    cold_begin_ = vram_count + ram_count;
    std::size_t vram = 0;
    std::size_t ram = vram_count;
    active_ = cold_begin_;
    for (std::size_t id = 0; id < layer_size_; ++id) {
        const auto& expert = layer[id];
        experts_[id] = expert;
        if (expert.tok_cnt == 0) {
            continue;
        }
        switch (classify(expert)) {
        case Residency::VramResident: order_[vram++] = id; break;
        case Residency::RamResident:  order_[ram++] = id; break;
        case Residency::StorageCold:  order_[active_++] = id; break;
        }
    }

    const auto cold = std::span(order_).subspan(cold_begin_, active_ - cold_begin_);
    const auto precedes = [this](std::size_t a, std::size_t b) {
        return higher_density(experts_[a], experts_[b], a < b);
    };
    std::make_heap(cold.begin(), cold.end(), precedes);
    std::sort_heap(cold.begin(), cold.end(), precedes);

    // The live suffix holds every submitted cold expert whose copy might
    // still be pending. Advance its left edge only as far as necessary.
    std::uint64_t reserved = 0;
    std::size_t released = 0;
    for (std::size_t i = 0; i < cold.size(); ++i) {
        const auto bytes = experts_[cold[i]].bytes;
        while (bytes > limits.max_staging_bytes - reserved) {
            reserved -= experts_[cold[released++]].bytes;
        }
        if (wave_count_ == 0 || waves_[wave_count_ - 1].after_copies != released ||
            waves_[wave_count_ - 1].count == limits.max_qd) {
            waves_[wave_count_++] = ReadWave{i, 0, released, 0};
        }
        auto& wave = waves_[wave_count_ - 1];
        ++wave.count;
        wave.bytes += bytes;
        reserved += bytes;
    }
    return status_ = Status::Ok;
}

} // namespace prefill_io
