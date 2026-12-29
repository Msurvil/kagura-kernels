#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace mem_plan {

using Bytes = std::uint64_t;
inline constexpr Bytes MiB = 1ULL << 20;
inline constexpr Bytes GiB = 1ULL << 30;

enum class Precision : std::uint8_t { fp8, mxfp4, int2, bit1_5 };
std::string_view name(Precision precision);
Bytes packed_bytes(std::uint64_t parameters, Precision precision);

struct Sensitivity {
    double weights = 1;
    double experts = 1;
    double rank_exponent = 0.5; // Cumulative probability at rank r is (r / experts)^exponent.
};

struct Layer {
    std::uint64_t weight_params = 0;
    Bytes kv_bytes_per_token = 0;
    std::uint32_t experts = 0;  // Zero for a dense layer.
    std::uint64_t expert_params = 0;
    std::uint32_t active_experts = 1;
    Sensitivity sensitivity;
};

struct Model {
    std::vector<Layer> layers;
    Bytes fixed_vram = 0;
    Bytes fixed_pinned = 0;
    Bytes fixed_pageable = 0;
    Bytes fixed_nvme = 0;
};

struct Hardware {
    Bytes vram_total = 0;
    Bytes ram_total = 0;
    Bytes nvme_total = 0;
    Bytes wddm_headroom = 0;
    Bytes os_reserve = 0;
    Bytes pinned_limit = std::numeric_limits<Bytes>::max();
    double vram_gib_s = 800;
    double pinned_gib_s = 24;
    double pageable_gib_s = 12;
    double nvme_gib_s = 4;
    double nvme_read_us = 60;
};

struct Staging {
    std::uint32_t buffers = 1; // Matched device and pinned buffers, one slot each.
    double exposed_fraction = 1; // Fraction of miss time on the critical path.
};

struct Request {
    std::uint32_t context_tokens = 4096;
    std::uint32_t concurrency = 1;
    std::uint32_t page_tokens = 16;
    std::uint64_t min_ctx_pages = 0; // Across all sequences.
    std::uint32_t min_dyn_slots = 1; // Per expert layer.
    double kl_penalty_us = 1000;
    std::array<double, 4> kl = {0, 0.003, 0.035, 0.095}; // In Precision order.
    double host_rank_exponent = 0.6;
    double base_decode_us = 1;
};

struct Problem {
    Model model;
    Hardware hardware;
    Request request;
    std::vector<Staging> staging{{1, 1.0}, {2, 0.65}};
};

struct Shortfall {
    // Exact extra bytes required, including reserves. The pin limit overlaps RAM.
    Bytes vram = 0;
    Bytes ram = 0;
    Bytes pinned = 0;
    Bytes nvme = 0;
    bool any() const noexcept { return vram || ram || pinned || nvme; }
};

struct LayerPlan {
    Precision weights = Precision::fp8;
    Precision tail = Precision::fp8;
    std::uint32_t static_core = 0;
    std::uint32_t dyn_vram_slots = 0;
    Bytes weight_bytes = 0;
    Bytes core_bytes = 0;
    Bytes dynamic_bytes = 0;
    Bytes nvme_bytes = 0;
    double vram_hit = 0;
    double latency_us = 0; // Excludes shared KV reads and base decode cost.
    double weighted_kl = 0;
};

struct Plan {
    Hardware hardware;
    Request request;
    Shortfall shortfall;
    bool feasible() const noexcept { return !shortfall.any(); }

    std::vector<LayerPlan> layers;
    std::uint64_t kv_pages = 0;
    Bytes kv_bytes = 0;
    Bytes fixed_vram = 0, fixed_pinned = 0, fixed_pageable = 0, fixed_nvme = 0;
    Bytes weight_bytes = 0, core_bytes = 0, dynamic_bytes = 0;
    Staging staging{0, 0};
    Bytes staging_bytes = 0; // On each of device and pinned host.
    Bytes slot_bytes = 0;
    std::uint64_t pinned_slots = 0, pageable_slots = 0;
    double pinned_hit = 0, pageable_hit = 0; // Conditional on VRAM miss.
    Bytes vram_used = 0, ram_pinned = 0, ram_pageable = 0, nvme_used = 0;
    double latency_us = 0, tokens_per_second = 0, weighted_kl = 0, objective_us = 0;
};

// Keeps scratch storage and output capacity between calls. The reference is valid
// until the next solve on this instance. Use one instance per concurrent caller.
class Solver {
public:
    Solver();
    ~Solver();
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    const Plan& solve(const Problem& problem);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Plan solve(const Problem& problem);

// Cartesian product in context, concurrency, VRAM order. Inputs are unchanged.
std::vector<Plan> sweep(const Problem& base, std::span<const std::uint32_t> contexts,
                        std::span<const std::uint32_t> concurrencies,
                        std::span<const Bytes> vram_totals);

} // namespace mem_plan
