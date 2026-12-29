#include <wddm_vram/guard.hpp>

#include <algorithm>
#include <limits>

namespace wddm_vram {
namespace {

struct Tier {
    Pool pool;
    MiB Reservations::*size;
    MiB floor;
    MiB quantum;
};

// The same policy drives planning, confirmation and reverse-order recovery.
constexpr std::array<Tier, 3> tiers(const Config& c) noexcept {
    return {{
        {Pool::graph_cache, &Reservations::graph_mib, 0, 1},
        {Pool::moe_slots, &Reservations::moe_mib, c.min_moe_mib, c.moe_slot_mib},
        {Pool::kv_tail, &Reservations::kv_mib, c.min_kv_mib, c.kv_block_mib},
    }};
}

constexpr bool aligned(const Config& c, Reservations r) noexcept {
    return r.moe_mib % c.moe_slot_mib == 0 && r.kv_mib % c.kv_block_mib == 0;
}

constexpr bool overflows(MiB a, MiB b) noexcept {
    return b > std::numeric_limits<MiB>::max() - a;
}

constexpr void add(Reservations& r, Reservations delta) noexcept {
    r.weights_mib += delta.weights_mib;
    r.kv_mib += delta.kv_mib;
    r.moe_mib += delta.moe_mib;
    r.scratch_mib += delta.scratch_mib;
    r.graph_mib += delta.graph_mib;
}

constexpr void subtract(Reservations& r, Reservations delta) noexcept {
    r.weights_mib -= delta.weights_mib;
    r.kv_mib -= delta.kv_mib;
    r.moe_mib -= delta.moe_mib;
    r.scratch_mib -= delta.scratch_mib;
    r.graph_mib -= delta.graph_mib;
}

} // namespace

std::optional<Guard> Guard::create(Config c, Reservations existing) noexcept {
    if (c.reserve_headroom_mib == 0 || c.reserve_headroom_mib > c.capacity_mib ||
        c.moe_slot_mib == 0 || c.kv_block_mib == 0 ||
        c.min_moe_mib % c.moe_slot_mib != 0 || c.min_kv_mib % c.kv_block_mib != 0 ||
        c.stable_samples == 0 || c.regrow_hysteresis_mib == 0 ||
        c.regrow_step_mib < std::max(c.moe_slot_mib, c.kv_block_mib) ||
        !aligned(c, existing) || existing.moe_mib < c.min_moe_mib ||
        existing.kv_mib < c.min_kv_mib || existing.total_mib() > c.capacity_mib) {
        return std::nullopt;
    }
    return Guard(c, existing);
}

Decision Guard::check(Budget budget, Reservations request) const noexcept {
    Decision result;
    result.used_mib = static_cast<MiB>(current_.total_mib());
    if (budget.tracked_usage_bytes > budget.current_usage_bytes ||
        budget.tracked_usage_bytes > result.used_mib * bytes_per_mib ||
        !aligned(config_, request) ||
        overflows(target_.kv_mib, request.kv_mib) ||
        overflows(target_.moe_mib, request.moe_mib) ||
        overflows(target_.graph_mib, request.graph_mib)) {
        return result;
    }

    const auto local = std::min<std::uint64_t>(config_.capacity_mib,
                                               budget.local_budget_bytes / bytes_per_mib);
    const auto other = budget.current_usage_bytes - budget.tracked_usage_bytes;
    const auto overhead = config_.reserve_headroom_mib + other / bytes_per_mib
                          + (other % bytes_per_mib != 0);
    if (local >= overhead) {
        result.watermark_mib = static_cast<MiB>(local - overhead);
    }

    // Keep the full deficit even when external usage alone exhausts the budget.
    const auto baseline = overhead + result.used_mib;
    const auto projected = baseline + request.total_mib();
    if (projected <= local) {
        result.status = Status::ready;
        return result;
    }

    const auto reclaimable = std::uint64_t{current_.graph_mib}
                             + (current_.moe_mib - config_.min_moe_mib)
                             + (current_.kv_mib - config_.min_kv_mib);
    auto needed = projected - local;
    if (needed > reclaimable) {
        result.status = Status::blocked;
        needed = baseline > local ? baseline - local : 0;
    } else {
        result.status = Status::shrink_required;
    }

    for (const auto& tier : tiers(config_)) {
        if (needed == 0) {
            break;
        }
        const MiB before = current_.*tier.size;
        const MiB available = before - tier.floor;
        if (available == 0) {
            continue;
        }
        const auto rounded = ((needed + tier.quantum - 1) / tier.quantum) * tier.quantum;
        const auto freed = static_cast<MiB>(std::min<std::uint64_t>(rounded, available));
        result.changes_[result.count_++] = {tier.pool, before, before - freed};
        needed -= std::min<std::uint64_t>(freed, needed);
    }
    return result;
}

Decision Guard::try_reserve(Budget budget, Reservations request) noexcept {
    const auto result = check(budget, request);
    stable_ = 0;
    if (result.status == Status::ready) {
        // Current fits in capacity. Only the three elastic targets can exceed current.
        add(current_, request);
        add(target_, request);
    }
    return result;
}

Decision Guard::poll(Budget budget) noexcept {
    auto result = check(budget);
    if (result.status != Status::ready || current_ == target_) {
        stable_ = 0;
        return result;
    }

    const MiB slack = result.watermark_mib - result.used_mib;
    if (slack <= config_.regrow_hysteresis_mib) {
        stable_ = 0;
        return result;
    }
    const MiB room = std::min(config_.regrow_step_mib, slack - config_.regrow_hysteresis_mib);
    const auto policy = tiers(config_);
    for (auto it = policy.rbegin(); it != policy.rend(); ++it) {
        MiB& current = current_.*it->size;
        const MiB missing = target_.*it->size - current;
        if (missing == 0) {
            continue;
        }
        const MiB step = std::min(missing, room) / it->quantum * it->quantum;
        // Do not skip an outstanding higher priority pool when its unit cannot fit.
        if (step == 0) {
            stable_ = 0;
            return result;
        }
        smallest_step_mib_ = stable_ == 0 ? step : std::min(step, smallest_step_mib_);
        if (++stable_ == config_.stable_samples) {
            stable_ = 0;
            result.status = Status::regrown;
            result.changes_[result.count_++] = {it->pool, current, current + smallest_step_mib_};
            current += smallest_step_mib_;
        }
        return result;
    }
    return result;
}

bool Guard::confirm_shrink(Resize change) noexcept {
    for (const auto& tier : tiers(config_)) {
        if (change.pool != tier.pool) {
            continue;
        }
        MiB& current = current_.*tier.size;
        if (current != change.before_mib || change.after_mib >= current ||
            change.after_mib < tier.floor || change.after_mib % tier.quantum != 0) {
            return false;
        }
        current = change.after_mib;
        stable_ = 0;
        return true;
    }
    return false;
}

bool Guard::release(Reservations amount) noexcept {
    if (amount.weights_mib > current_.weights_mib || amount.scratch_mib > current_.scratch_mib ||
        amount.graph_mib > current_.graph_mib ||
        amount.kv_mib > current_.kv_mib - config_.min_kv_mib ||
        amount.moe_mib > current_.moe_mib - config_.min_moe_mib || !aligned(config_, amount)) {
        return false;
    }
    subtract(current_, amount);
    subtract(target_, amount);
    stable_ = 0;
    return true;
}

void Guard::forget_regrowth() noexcept {
    target_ = current_;
    stable_ = 0;
}

} // namespace wddm_vram
