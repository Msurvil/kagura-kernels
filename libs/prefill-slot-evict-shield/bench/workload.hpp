#pragma once

#include <evict_shield/slot_manager.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace workload {

inline constexpr evict_shield::Config config{128, 90, 8};
inline constexpr std::size_t prompt = 1024;
inline constexpr std::size_t decode = 64;
inline constexpr std::size_t hot = 64;

struct Totals {
    std::size_t decode_accesses = 0;
    std::size_t shield_hits = 0;
    std::size_t lru_hits = 0;
    std::size_t prefill_misses = 0;
    std::size_t lru_prefill_misses = 0;
    bool valid = true;
};

// Untimed oracle. The first element is most recent. On a full miss, shifting
// the prefix one place to the right drops exactly the oldest resident.
class PlainLru {
public:
    bool touch(evict_shield::ExpertId key) {
        const auto end = keys_.begin() + static_cast<std::ptrdiff_t>(used_);
        auto pos = std::find(keys_.begin(), end, key);
        const bool hit = pos != end;
        if (!hit) {
            if (used_ == keys_.size()) {
                --pos;
            } else {
                ++used_;
            }
        }
        std::move_backward(keys_.begin(), pos, pos + 1);
        keys_.front() = key;
        return hit;
    }

private:
    std::array<evict_shield::ExpertId, config.capacity> keys_{};
    std::size_t used_ = 0;
};

inline Totals replay(std::size_t requests) {
    using evict_shield::Status;
    evict_shield::SlotManager manager(config);
    PlainLru lru;
    Totals totals;
    for (std::size_t i = 0; i < 2 * hot; ++i) {
        const auto key = i % hot;
        const auto access = manager.DecodeStep(key);
        const bool hit = lru.touch(key);
        totals.valid &= (access.status == Status::Hit) == hit;
    }

    for (std::size_t request = 0; request < requests; ++request) {
        const evict_shield::ExpertId base = 10000 + request * 2048;
        totals.valid &= manager.EnterPrefill(request, prompt);
        for (std::size_t token = 0; token < prompt; ++token) {
            const auto key = base + token;
            const auto access = manager.PrefillStep(key, token);
            totals.valid &= access.slot != evict_shield::no_slot;
            totals.prefill_misses += access.status == Status::Inserted;
            totals.lru_prefill_misses += !lru.touch(key);
        }
        totals.valid &= manager.ExitPrefill();

        // Two routes per token. In each eight-token block, fourteen routes
        // revisit the hot set, one reuses the prompt tail and one is new.
        std::size_t cursor = 13 * request;
        for (std::size_t route = 0; route < 2 * decode; ++route) {
            evict_shield::ExpertId key;
            if (route % 16 == 7) {
                key = base + prompt - config.tail_tokens + route / 16;
            } else if (route % 16 == 15) {
                key = base + prompt + route / 16;
            } else {
                key = cursor++ % hot;
            }
            const auto access = manager.DecodeStep(key);
            totals.valid &= access.slot != evict_shield::no_slot;
            totals.shield_hits += access.status == Status::Hit;
            totals.lru_hits += lru.touch(key);
            ++totals.decode_accesses;
        }
        totals.valid &= manager.CheckInvariants();
    }
    return totals;
}

}  // namespace workload
