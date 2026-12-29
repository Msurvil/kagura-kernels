#include "wddm/guard.hpp"

#include <limits>
#include <stdexcept>

namespace wddm {
namespace {

constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();

template<class T>
constexpr T excess(T value, T floor) noexcept {
    return value > floor ? value - floor : 0;
}

// Avoid intermediate overflow in both ceil(need / unit) and the product
// for the last unit, which can exceed the representable number of bytes.
std::uint32_t release(std::uint64_t& need, std::uint64_t unit,
                      std::uint32_t available) noexcept {
    const auto count = need / unit + (need % unit != 0);
    if (count <= available) {
        need = 0;
        return static_cast<std::uint32_t>(count);
    }
    need -= unit * available;
    return available;
}

std::uint32_t restore(std::uint64_t& space, std::uint64_t unit,
                      std::uint32_t desired) noexcept {
    const auto fit = space / unit;
    const auto count = fit < desired ? static_cast<std::uint32_t>(fit) : desired;
    space -= count * unit;
    return count;
}

} // namespace

std::uint64_t GuardConfig::resident_bytes(Residency current) const noexcept {
    auto bytes = current.spec_draft ? spec_draft_bytes : 0;
    if (current.dyn_slots && dyn_slot_bytes > (limit - bytes) / current.dyn_slots) {
        return limit;
    }
    bytes += dyn_slot_bytes * current.dyn_slots;
    if (current.kv_pages && kv_page_bytes > (limit - bytes) / current.kv_pages) {
        return limit;
    }
    return bytes + kv_page_bytes * current.kv_pages;
}

WddmPressureGuard::WddmPressureGuard(GuardConfig config) : config_(config) {
    if (!config.min_headroom_bytes ||
        config.min_headroom_bytes >= config.regrow_above_bytes ||
        !config.dyn_slot_bytes || !config.kv_page_bytes || !config.spec_draft_bytes) {
        throw std::invalid_argument("Invalid VRAM watermarks or resource sizes");
    }
}

Decision WddmPressureGuard::step(VramBudget budget, Residency current,
                                 Residency target, std::uint64_t pending_bytes) noexcept {
    const auto& c = config_;
    const auto free = budget.free_dedicated_vram();
    const auto after_pending = excess(free, pending_bytes);
    const auto spill = budget.effective_spill_bytes();
    Actions actions{};

    if (spill || after_pending < c.min_headroom_bytes) {
        quiet_epochs_ = 0;
        const auto slots = excess(current.dyn_slots, c.min_dyn_slots);
        const auto pages = excess(current.kv_pages, c.min_kv_pages);
        const auto shortage = excess(c.min_headroom_bytes, after_pending);
        const auto overrun = excess(pending_bytes, free);
        if (shortage > limit - overrun || shortage + overrun > limit - spill) {
            // An unrepresentable request can never be safe to admit.
            state_ = PressureState::RedEmergency;
            return {state_, {slots, pages, current.spec_draft}, false};
        }

        auto need = shortage + overrun + spill;
        actions.evict_dyn_expert_slots = release(need, c.dyn_slot_bytes, slots);
        actions.offload_kv_pages = release(need, c.kv_page_bytes, pages);
        if (need && current.spec_draft) {
            actions.disable_spec_draft = true;
            need = excess(need, c.spec_draft_bytes);
        }
        const bool covered = !need &&
            pending_bytes <= budget.dedicated_budget_bytes &&
            c.min_headroom_bytes <= budget.dedicated_budget_bytes - pending_bytes;
        state_ = spill || !covered || actions.disable_spec_draft
            ? PressureState::RedEmergency : PressureState::YellowTrim;
        return {state_, actions, covered};
    }

    if (state_ != PressureState::Green) {
        state_ = PressureState::RegrowCooldown;
        if (after_pending <= c.regrow_above_bytes) {
            quiet_epochs_ = 0;
            return {state_, actions, true};
        }
        if (quiet_epochs_ < c.cooldown_epochs) {
            ++quiet_epochs_;
            return {state_, actions, true};
        }
        state_ = PressureState::Green;
    }

    if (after_pending > c.regrow_above_bytes) {
        auto space = after_pending - c.regrow_above_bytes;
        if (target.spec_draft && !current.spec_draft && space >= c.spec_draft_bytes) {
            actions.enable_spec_draft = true;
            space -= c.spec_draft_bytes;
        }
        actions.reload_kv_pages = restore(space, c.kv_page_bytes,
                                         excess(target.kv_pages, current.kv_pages));
        actions.restore_dyn_expert_slots = restore(space, c.dyn_slot_bytes,
                                                    excess(target.dyn_slots, current.dyn_slots));
    }
    return {state_, actions, true};
}

} // namespace wddm
