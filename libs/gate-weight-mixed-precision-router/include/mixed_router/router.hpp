#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mixed_router {

enum class TierLocation : std::uint8_t { VRAM_HI, RAM_HI, RAM_LO, NVME_LO };
enum class PrecisionKind : std::uint8_t { MXFP4, IQ2_XXS, IQ1_S };

struct Decision {
    TierLocation location;
    PrecisionKind precision;
    bool is_upgraded;    // Served high despite a low request.
    bool is_downgraded;  // Served low despite a high request.

    bool operator==(const Decision&) const = default;
};

struct LayerView {
    std::size_t top_k;
    std::span<const std::uint32_t> expert_ids; // Token-major [M][K].
    std::span<const float> gate_weights;
};

// Bit i % 64 of word i / 64 signifies residency of expert i.
// An empty span is an all-zero bitmap. Overlap between tiers is allowed.
struct Residency {
    std::uint32_t expert_count;
    std::span<const std::uint64_t> vram_hi;
    std::span<const std::uint64_t> ram_hi;
    std::span<const std::uint64_t> ram_lo;
    std::span<const std::uint64_t> nvme_lo;
};

struct Policy {
    float tau_gate = 0.15f;
    std::size_t top_n_force_hi = 1;
    std::size_t max_hi_ram_fetches_per_layer = std::numeric_limits<std::size_t>::max();
    float sensitivity_boost = 0.5f;
};

enum class RouteStatus {
    ok, invalid_input, insufficient_storage, missing_expert, infeasible_budget
};

struct RouteResult {
    RouteStatus status;
    std::size_t hi_ram_fetches;
};

// Output and scratch must each have >= M*K elements and be disjoint from
// one another and the inputs. Only consume decisions on RouteStatus::ok.
// A RAM_HI-only expert requires one fetch even below the gate threshold.
// All other RAM_HI slots compete by weight, then earlier flat index.
[[nodiscard]] RouteResult route_layer_precision(
    std::size_t layer, LayerView activations, std::span<const float> layer_sensitivity,
    Residency residency, const Policy& policy, std::span<Decision> output,
    std::span<std::uint32_t> scratch) noexcept;

} // namespace mixed_router
