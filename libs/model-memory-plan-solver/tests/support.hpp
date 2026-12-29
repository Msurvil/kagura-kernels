#pragma once

#include "mem_plan/solver.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace test {

inline void check(bool value, const char* expression, const char* file, int line) {
    if (!value) {
        std::cerr << file << '(' << line << ") failed " << expression << '\n';
        std::abort();
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline bool close(double a, double b) {
    return std::abs(a - b) <= 2e-11 * std::max({1., std::abs(a), std::abs(b)});
}

template<class E, class F> void expect_throw(F operation) {
    try {
        operation();
    } catch (const E&) {
        return;
    }
    CHECK(false);
}

inline mem_plan::Problem fixture() {
    using namespace mem_plan;
    Problem p;
    p.request.context_tokens = 257;
    p.request.concurrency = 3;
    p.request.min_dyn_slots = 2;
    p.request.page_tokens = 16;
    p.model.layers = {{16 * MiB, 4096, 4, 16 * MiB, 2, {2, 3, 1}}};
    p.model.fixed_vram = 4 * MiB;
    p.model.fixed_pinned = MiB;
    p.model.fixed_pageable = 2 * MiB;
    p.model.fixed_nvme = 6 * MiB;
    p.hardware = {18 * MiB + 51 * 65536, 16 * MiB, 18 * MiB, 2 * MiB, 4 * MiB, 7 * MiB};
    p.request.host_rank_exponent = 1;
    return p;
}

// Independent byte accounting for test inputs with moderate parameter counts.
inline mem_plan::Bytes size_at(mem_plan::Bytes params, mem_plan::Precision q) {
    constexpr unsigned rates[] = {16, 8, 4, 3};
    return (params * rates[static_cast<unsigned>(q)] + 15) / 16;
}

inline void verify(const mem_plan::Problem& p, const mem_plan::Plan& plan) {
    using namespace mem_plan;
    const auto& [model, hw, r, unused] = p;
    CHECK(plan.feasible());
    CHECK(plan.layers.size() == model.layers.size());
    CHECK(plan.vram_used + hw.wddm_headroom <= hw.vram_total);
    CHECK(plan.ram_pinned + plan.ram_pageable + hw.os_reserve <= hw.ram_total);
    CHECK(plan.ram_pinned <= hw.pinned_limit);
    CHECK(plan.nvme_used <= hw.nvme_total);
    const Bytes pages = ((Bytes{r.context_tokens} + r.page_tokens - 1) / r.page_tokens) * r.concurrency;
    CHECK(plan.kv_pages == std::max(pages, r.min_ctx_pages));
    CHECK(plan.kv_pages >= r.min_ctx_pages);
    Bytes weights = 0, cores = 0, lru = 0, disk = model.fixed_nvme, kv = 0, experts = 0;
    double kl = 0;
    for (std::size_t i = 0; i < plan.layers.size(); ++i) {
        const auto& l = model.layers[i];
        const auto& a = plan.layers[i];
        CHECK(a.weight_bytes == test::size_at(l.weight_params, a.weights));
        CHECK(a.core_bytes == a.static_core * l.expert_params);
        CHECK(a.dynamic_bytes == a.dyn_vram_slots * test::size_at(l.expert_params, a.tail));
        CHECK(a.nvme_bytes == a.core_bytes + (l.experts - a.static_core) * test::size_at(l.expert_params, a.tail));
        CHECK(a.static_core + a.dyn_vram_slots <= l.experts);
        if (l.experts) {
            CHECK(a.dyn_vram_slots >= r.min_dyn_slots);
            CHECK(plan.slot_bytes >= test::size_at(l.expert_params, a.tail));
            if (a.static_core) CHECK(plan.slot_bytes >= l.expert_params);
            const double coverage = double(a.static_core + a.dyn_vram_slots) / l.experts;
            CHECK(test::close(a.vram_hit, std::pow(coverage, l.sensitivity.rank_exponent)));
        }
        weights += a.weight_bytes;
        cores += a.core_bytes;
        lru += a.dynamic_bytes;
        disk += a.nvme_bytes;
        kv += l.kv_bytes_per_token * r.page_tokens * plan.kv_pages;
        experts += l.experts;
        kl += a.weighted_kl;
    }
    CHECK(test::close(kl, plan.weighted_kl));
    CHECK(plan.weight_bytes == weights && plan.core_bytes == cores && plan.dynamic_bytes == lru);
    CHECK(plan.kv_bytes == kv && plan.nvme_used == disk);
    CHECK(plan.staging_bytes == plan.staging.buffers * plan.slot_bytes);
    CHECK(plan.vram_used == model.fixed_vram + weights + cores + lru + kv + plan.staging_bytes);
    CHECK(plan.pinned_slots + plan.pageable_slots <= experts);
    CHECK(plan.ram_pinned == model.fixed_pinned + plan.staging_bytes + plan.pinned_slots * plan.slot_bytes);
    CHECK(plan.ram_pageable == model.fixed_pageable + plan.pageable_slots * plan.slot_bytes);
    CHECK(test::close(plan.tokens_per_second * plan.latency_us, 1e6));
    CHECK(test::close(plan.objective_us, plan.latency_us + r.kl_penalty_us * kl));
}

} // namespace test
