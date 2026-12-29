#include "mixed_router/router.hpp"

#include <bit>
#include <cmath>
#include <utility>

namespace mixed_router {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bool valid(float x) noexcept {
    return std::isfinite(x) && x >= 0;
}

// For nonnegative binary32, magnitude bits have numeric order. Coalesce
// signed zeros and append the inverse slot number to break ties uniquely.
// Sensitivity is shared by this layer, so no rounded products are needed.
std::uint64_t rank_key(std::span<const float> weights, std::uint32_t slot) noexcept {
    auto magnitude = std::bit_cast<std::uint32_t>(weights[slot]) & 0x7fffffffU;
    return (std::uint64_t{magnitude} << 32) | ~slot;
}

// Partition the n largest keys into the prefix and return its minimum.
// Discard at least one varying bit per iteration, bounding work by 63
// partitions even for adversarial inputs. No recursion or hidden storage.
std::uint64_t select_best(std::span<std::uint32_t> slots,
                          std::span<const float> weights, std::size_t n) noexcept {
    while (n > 1) {
        const auto first = rank_key(weights, slots[0]);
        std::uint64_t varying = 0;
        for (auto slot : slots) {
            varying |= rank_key(weights, slot) ^ first;
        }
        const auto mask = std::bit_floor(varying);
        std::size_t split = 0;
        for (auto& slot : slots) {
            if (rank_key(weights, slot) & mask) {
                std::swap(slots[split++], slot);
            }
        }
        if (n <= split) {
            slots = slots.first(split);
        } else {
            slots = slots.subspan(split);
            n -= split;
        }
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < slots.size(); ++i) {
        if (rank_key(weights, slots[i]) > rank_key(weights, slots[best])) {
            best = i;
        }
    }
    std::swap(slots[0], slots[best]);
    return rank_key(weights, slots[0]);
}

bool resident(std::span<const std::uint64_t> map, std::size_t word,
              std::uint64_t bit) noexcept {
    return !map.empty() && (map[word] & bit) != 0;
}

constexpr Decision ram_high{TierLocation::RAM_HI, PrecisionKind::IQ2_XXS, false, false};

} // namespace

RouteResult route_layer_precision(
    std::size_t layer, LayerView activations, std::span<const float> layer_sensitivity,
    Residency residency, const Policy& policy, std::span<Decision> output,
    std::span<std::uint32_t> scratch) noexcept {
    const auto [k, ids, weights] = activations;
    const auto count = ids.size();
    const auto words = (std::uint64_t{residency.expert_count} + 63) / 64;
    const auto complete = [words](auto map) { return map.empty() || map.size() >= words; };
    if (k == 0 || count % k != 0 || count != weights.size() ||
        count > std::numeric_limits<std::uint32_t>::max() ||
        layer >= layer_sensitivity.size() || !valid(layer_sensitivity[layer]) ||
        !valid(policy.tau_gate) || !valid(policy.sensitivity_boost) ||
        !complete(residency.vram_hi) || !complete(residency.ram_hi) ||
        !complete(residency.ram_lo) || !complete(residency.nvme_lo)) {
        return {RouteStatus::invalid_input, 0};
    }
    if (output.size() < count || scratch.size() < count) {
        return {RouteStatus::insufficient_storage, 0};
    }

    const double scale = 1.0 + double(policy.sensitivity_boost) * layer_sensitivity[layer];
    std::size_t mandatory = 0;
    std::size_t candidates = 0;
    for (std::size_t row = 0; row < count; row += k) {
        // Reuse space beyond prior candidates for this token's top-N.
        std::uint64_t cutoff = std::numeric_limits<std::uint64_t>::max();
        if (policy.top_n_force_hi >= k) {
            cutoff = 0;
        } else if (policy.top_n_force_hi != 0) {
            auto indices = scratch.subspan(candidates, k);
            for (std::size_t j = 0; j < k; ++j) {
                indices[j] = static_cast<std::uint32_t>(row + j);
            }
            cutoff = select_best(indices, weights, policy.top_n_force_hi);
        }

        for (std::size_t i = row; i < row + k; ++i) {
            const auto id = ids[i];
            if (id >= residency.expert_count || !valid(weights[i])) {
                return {RouteStatus::invalid_input, 0};
            }
            const auto slot = static_cast<std::uint32_t>(i);
            const auto word = id / 64;
            const auto bit = std::uint64_t{1} << (id % 64);
            const bool want_hi = weights[i] * scale >= policy.tau_gate ||
                                 rank_key(weights, slot) >= cutoff;
            if (resident(residency.vram_hi, word, bit)) {
                output[i] = {TierLocation::VRAM_HI, PrecisionKind::MXFP4, !want_hi, false};
                continue;
            }
            const bool ram_hi = resident(residency.ram_hi, word, bit);
            const bool ram_lo = resident(residency.ram_lo, word, bit);
            if (!ram_lo && !resident(residency.nvme_lo, word, bit)) {
                if (!ram_hi) {
                    return {RouteStatus::missing_expert, 0};
                }
                if (++mandatory > policy.max_hi_ram_fetches_per_layer) {
                    return {RouteStatus::infeasible_budget, 0};
                }
                output[i] = ram_high;
                output[i].is_upgraded = !want_hi;
                continue;
            }
            output[i] = {ram_lo ? TierLocation::RAM_LO : TierLocation::NVME_LO,
                         PrecisionKind::IQ1_S, false, want_hi};
            if (want_hi && ram_hi) {
                scratch[candidates++] = slot;
            }
        }
    }

    const auto remaining = policy.max_hi_ram_fetches_per_layer - mandatory;
    if (remaining < candidates) {
        if (remaining != 0) {
            select_best(scratch.first(candidates), weights, remaining);
        }
        candidates = remaining;
    }
    for (auto slot : scratch.first(candidates)) {
        output[slot] = ram_high;
    }
    return {RouteStatus::ok, mandatory + candidates};
}

} // namespace mixed_router
