#include "mem_plan/solver.hpp"
#include "knapsack.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mem_plan {
namespace {

constexpr std::array precisions{Precision::fp8, Precision::mxfp4, Precision::int2, Precision::bit1_5};

constexpr std::size_t index(Precision p) { return static_cast<std::size_t>(p); }

Bytes add(Bytes a, Bytes b) {
    if (a > std::numeric_limits<Bytes>::max() - b) throw std::overflow_error("byte sum");
    return a + b;
}

Bytes multiply(Bytes a, Bytes b) {
    if (b && a > std::numeric_limits<Bytes>::max() / b) throw std::overflow_error("byte product");
    return a * b;
}

Bytes missing(Bytes required, Bytes available) { return required > available ? required - available : 0; }

double transfer(Bytes bytes, double gib_s) {
    return static_cast<double>(bytes) * (1e6 / GiB) / gib_s;
}

double hit(Bytes rank, Bytes count, double exponent) {
    return count ? std::pow(static_cast<double>(rank) / static_cast<double>(count), exponent) : 0;
}

void require(bool condition, const char* explanation) {
    if (!condition) throw std::invalid_argument(explanation);
}

void nonnegative(double x) {
    require(std::isfinite(x) && x >= 0, "expected a finite nonnegative value");
}

void exponent(double x) {
    require(x > 0 && x <= 1, "rank exponent must be in (0, 1]");
}

double checked_score(double x) {
    if (!std::isfinite(x)) throw std::overflow_error("modeled score");
    return x;
}

struct Bounds {
    Bytes pages = 0, kv = 0;
    Bytes device = 0, pinned = 0, host = 0; // Minimums including reserves, before staging.
    Bytes disk = 0, max_disk = 0;
    Bytes experts = 0, min_slot = 0;
    std::uint32_t min_buffers = 0;
    double base_us = 0;
};

Bounds analyze(const Problem& problem, std::vector<Bytes>& widths) {
    const auto& [model, hw, req, staging] = problem;
    require(req.page_tokens && req.concurrency && req.context_tokens, "empty page, batch or context");
    require(!staging.empty(), "at least one staging configuration is required");
    nonnegative(req.kl_penalty_us);
    for (double x : req.kl) nonnegative(x);
    exponent(req.host_rank_exponent);
    require(std::isfinite(req.base_decode_us) && req.base_decode_us > 0, "invalid base latency");
    nonnegative(hw.nvme_read_us);
    require(std::isfinite(hw.vram_gib_s) && hw.vram_gib_s > 0 &&
            hw.pinned_gib_s > 0 && hw.pinned_gib_s <= hw.vram_gib_s &&
            hw.pageable_gib_s > 0 && hw.pageable_gib_s <= hw.pinned_gib_s &&
            hw.nvme_gib_s > 0 && hw.nvme_gib_s <= hw.pageable_gib_s, "invalid tier bandwidths");

    Bounds b;
    b.min_buffers = staging.front().buffers;
    for (const auto& s : staging) {
        require(s.exposed_fraction >= 0 && s.exposed_fraction <= 1, "invalid exposed fraction");
        b.min_buffers = std::min(b.min_buffers, s.buffers);
    }
    const Bytes per_sequence = 1 + (req.context_tokens - 1) / req.page_tokens;
    b.pages = std::max(req.min_ctx_pages, multiply(per_sequence, req.concurrency));
    b.pinned = model.fixed_pinned;
    b.host = add(add(b.pinned, model.fixed_pageable), hw.os_reserve);
    b.device = add(model.fixed_vram, hw.wddm_headroom);
    b.disk = b.max_disk = model.fixed_nvme;
    Bytes kv_per_token = 0, max_variable = 0;
    widths.clear();
    for (const Layer& l : model.layers) {
        const auto& s = l.sensitivity;
        nonnegative(s.weights);
        nonnegative(s.experts);
        exponent(s.rank_exponent);
        kv_per_token = add(kv_per_token, l.kv_bytes_per_token);
        max_variable = add(max_variable, l.weight_params);
        b.device = add(b.device, packed_bytes(l.weight_params, Precision::bit1_5));
        if (!l.experts) continue;
        require(l.expert_params && l.active_experts && l.active_experts <= l.experts,
                "invalid expert shape");
        require(req.min_dyn_slots <= l.experts, "minimum LRU count exceeds layer expert count");
        const Bytes minimum = packed_bytes(l.expert_params, Precision::bit1_5);
        b.experts = add(b.experts, l.experts);
        b.device = add(b.device, multiply(minimum, req.min_dyn_slots));
        b.disk = add(b.disk, multiply(minimum, l.experts));
        const Bytes full = multiply(l.expert_params, l.experts);
        b.max_disk = add(b.max_disk, full);
        max_variable = add(max_variable, full);
        b.min_slot = std::max(b.min_slot, minimum);
        for (auto q : precisions) widths.push_back(packed_bytes(l.expert_params, q));
    }
    // max_variable bounds every sum inside the DP, including rejected states.
    if (widths.empty()) widths.push_back(0);
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
    b.kv = multiply(multiply(kv_per_token, req.page_tokens), b.pages);
    b.device = add(b.device, b.kv);
    b.base_us = checked_score(req.base_decode_us +
        transfer(multiply(kv_per_token, req.context_tokens), hw.vram_gib_s));
    return b;
}

Shortfall diagnose(const Bounds& b, const Hardware& hw) {
    const Bytes stage = multiply(b.min_slot, b.min_buffers);
    return {missing(add(b.device, stage), hw.vram_total),
            missing(add(b.host, stage), hw.ram_total),
            missing(add(b.pinned, stage), hw.pinned_limit),
            missing(b.disk, hw.nvme_total)};
}

// For equal-size inclusive host slots, moving a hit from a slower tier to a
// faster one cannot increase latency. Fill pinned first, then pageable.
void allocate_host(Plan& plan, const Bounds& b) {
    const auto& hw = plan.hardware;
    const Bytes room = hw.ram_total - b.host - plan.staging_bytes;
    const Bytes pin_room = hw.pinned_limit - b.pinned - plan.staging_bytes;
    const Bytes slots = plan.slot_bytes ? std::min(b.experts, room / plan.slot_bytes) : 0;
    plan.pinned_slots = plan.slot_bytes ? std::min(slots, pin_room / plan.slot_bytes) : 0;
    plan.pageable_slots = slots - plan.pinned_slots;
    plan.ram_pinned = b.pinned + plan.staging_bytes + plan.pinned_slots * plan.slot_bytes;
    plan.ram_pageable = plan.fixed_pageable + plan.pageable_slots * plan.slot_bytes;
    const double power = plan.request.host_rank_exponent;
    plan.pinned_hit = hit(plan.pinned_slots, b.experts, power);
    plan.pageable_hit = hit(slots, b.experts, power) - plan.pinned_hit;
}

double miss_time(const Plan& plan, Bytes bytes) {
    const Hardware& hw = plan.hardware;
    const double disk = std::max(0., 1 - plan.pinned_hit - plan.pageable_hit);
    return plan.staging.exposed_fraction * (
        plan.pinned_hit * transfer(bytes, hw.pinned_gib_s)
        + plan.pageable_hit * transfer(bytes, hw.pageable_gib_s)
        + disk * (transfer(bytes, hw.nvme_gib_s) + hw.nvme_read_us));
}

} // namespace

std::string_view name(Precision precision) {
    constexpr std::array<std::string_view, 4> labels{"FP8", "MXFP4", "2-bit", "1.5-bit"};
    return labels.at(index(precision));
}

Bytes packed_bytes(std::uint64_t parameters, Precision precision) {
    // Half-bit units. Split before multiplying to keep UINT64_MAX representable.
    constexpr std::array<unsigned, 4> units{16, 8, 4, 3};
    const auto rate = units.at(index(precision));
    return (parameters / 16) * rate + ((parameters % 16) * rate + 15) / 16;
}

struct Solver::Impl {
    detail::Knapsack dp;
    Plan output;
    std::vector<Bytes> widths;
    std::vector<double> hits;

    void group_options(const Layer& l, const Plan& p, Bytes extra_vram) {
        const auto& r = p.request;
        const double bandwidth = p.hardware.vram_gib_s;
        auto add_option = [&](detail::Option o) {
            o.cost = checked_score(o.latency + r.kl_penalty_us * o.kl);
            dp.add(o);
        };
        for (auto q : precisions) {
            const Bytes bytes = packed_bytes(l.weight_params, q);
            const double kl = bytes ? l.sensitivity.weights * r.kl[index(q)] : 0;
            add_option({bytes, 0, transfer(bytes, bandwidth), kl, 0, q});
            if (!bytes) break;
        }
        if (!dp.finish_group()) throw std::logic_error("missing weight minimum");
        if (!l.experts) return;

        const Bytes n = l.experts;
        const Bytes m = r.min_dyn_slots;
        const Bytes fp8 = l.expert_params;
        // Reserve every other group's minimum first. Index coverage relative
        // to the mandatory LRU count, even when the layer has billions of IDs.
        const Bytes minimum = packed_bytes(fp8, Precision::bit1_5);
        const Bytes extra_slots = std::min(n - m, extra_vram / minimum);
        if (extra_slots >= hits.max_size()) throw std::length_error("coverage table too large");
        hits.resize(static_cast<std::size_t>(extra_slots + 1));
        for (Bytes i = 0; i <= extra_slots; ++i)
            hits[static_cast<std::size_t>(i)] = hit(m + i, n, l.sensitivity.rank_exponent);
        for (auto q : precisions) {
            const Bytes bytes = packed_bytes(l.expert_params, q);
            const Bytes upgrade = m * (bytes - minimum);
            if (bytes > p.slot_bytes || upgrade > extra_vram) continue;
            const Bytes spare = extra_vram - upgrade;
            const double miss = miss_time(p, bytes);
            const Bytes max_core = fp8 <= p.slot_bytes ? std::min(n - m, spare / fp8) : 0;
            for (Bytes c = 0; c <= max_core; ++c) {
                const double hot = hit(c, n, l.sensitivity.rank_exponent);
                const double kl = l.sensitivity.experts *
                    (hot * r.kl[0] + (1 - hot) * r.kl[index(q)]);
                const Bytes disk = c * fp8 + (n - c) * bytes;
                const double read = hot * transfer(fp8, bandwidth) + (1 - hot) * transfer(bytes, bandwidth);
                // For an FP8 tail, core and LRU entries cost the same. Use
                // the largest possible static prefix for each coverage level.
                const Bytes max_dyn = q == Precision::fp8 ? m :
                    m + std::min(n - c - m, (spare - c * fp8) / bytes);
                for (Bytes d = m; d <= max_dyn; ++d) {
                    const double h = hits[static_cast<std::size_t>(c + d - m)];
                    const double latency = l.active_experts * (read + (1 - h) * miss);
                    add_option({c * fp8 + d * bytes, disk, latency, kl, 0, q,
                                static_cast<std::uint32_t>(c), static_cast<std::uint32_t>(d), h});
                }
            }
        }
        if (!dp.finish_group()) throw std::logic_error("missing expert minimum");
    }

    void materialize(const Model& model, const Plan& layout, const Bounds& bounds) {
        auto layers = std::move(output.layers);
        output = layout;
        output.layers = std::move(layers);
        output.layers.clear();
        output.nvme_used = model.fixed_nvme;
        output.latency_us = bounds.base_us;
        std::size_t group = 0;
        for (const Layer& l : model.layers) {
            const auto& weights = dp.selected(group++);
            LayerPlan layer;
            layer.weights = weights.precision;
            layer.weight_bytes = weights.vram;
            layer.latency_us = weights.latency;
            layer.weighted_kl = weights.kl;
            if (l.experts) {
                const auto& e = dp.selected(group++);
                layer.tail = e.precision;
                layer.static_core = e.core;
                layer.dyn_vram_slots = e.dynamic;
                layer.core_bytes = l.expert_params * e.core;
                layer.dynamic_bytes = e.vram - layer.core_bytes;
                layer.nvme_bytes = e.disk;
                layer.vram_hit = e.hit;
                layer.latency_us += e.latency;
                layer.weighted_kl += e.kl;
            }
            output.weight_bytes += layer.weight_bytes;
            output.core_bytes += layer.core_bytes;
            output.dynamic_bytes += layer.dynamic_bytes;
            output.nvme_used += layer.nvme_bytes;
            output.latency_us += layer.latency_us;
            output.weighted_kl += layer.weighted_kl;
            output.layers.push_back(layer);
        }
        output.vram_used = model.fixed_vram + output.kv_bytes + output.staging_bytes
                         + output.weight_bytes + output.core_bytes + output.dynamic_bytes;
        output.tokens_per_second = checked_score(1e6 / output.latency_us);
        output.objective_us = checked_score(output.latency_us +
            output.request.kl_penalty_us * output.weighted_kl);
    }

    const Plan& run(const Problem& problem) {
        const auto& [model, hw, req, staging] = problem;
        const Bounds b = analyze(problem, widths);
        Plan layout;
        layout.hardware = hw;
        layout.request = req;
        layout.shortfall = diagnose(b, hw);
        if (!layout.feasible()) {
            output = layout;
            return output;
        }
        layout.kv_pages = b.pages;
        layout.kv_bytes = b.kv;
        layout.fixed_vram = model.fixed_vram;
        layout.fixed_pinned = model.fixed_pinned;
        layout.fixed_pageable = model.fixed_pageable;
        layout.fixed_nvme = model.fixed_nvme;
        const Bytes stage_limit = std::min({hw.vram_total - b.device, hw.ram_total - b.host,
                                            hw.pinned_limit - b.pinned});
        double best = std::numeric_limits<double>::infinity();
        for (auto width : widths) {
            if (width < b.min_slot) continue;
            layout.slot_bytes = width;
            for (auto stage : staging) {
                if (!width) stage = {0, 0};
                if (width && stage.buffers > stage_limit / width) continue;
                layout.staging = stage;
                layout.staging_bytes = width * stage.buffers;
                allocate_host(layout, b);
                const Bytes available = hw.vram_total - hw.wddm_headroom - model.fixed_vram
                                      - b.kv - layout.staging_bytes;
                dp.reset(available, hw.nvme_total - model.fixed_nvme, b.max_disk > hw.nvme_total);
                const Bytes extra_vram = hw.vram_total - b.device - layout.staging_bytes;
                for (const Layer& l : model.layers) group_options(l, layout, extra_vram);
                const double cost = checked_score(dp.optimize(best));
                if (cost < best) {
                    best = cost;
                    materialize(model, layout, b);
                }
                if (!width) break;
            }
        }
        return output;
    }
};

Solver::Solver() : impl_(std::make_unique<Impl>()) {}
Solver::~Solver() = default;
const Plan& Solver::solve(const Problem& problem) { return impl_->run(problem); }
Plan solve(const Problem& problem) { return Solver{}.solve(problem); }

std::vector<Plan> sweep(const Problem& base, std::span<const std::uint32_t> contexts,
                        std::span<const std::uint32_t> concurrencies,
                        std::span<const Bytes> vram_totals) {
    Solver engine;
    Problem problem = base;
    std::vector<Plan> results;
    for (auto context : contexts) {
        problem.request.context_tokens = context;
        for (auto concurrency : concurrencies) {
            problem.request.concurrency = concurrency;
            for (auto vram : vram_totals) {
                problem.hardware.vram_total = vram;
                results.push_back(engine.solve(problem));
            }
        }
    }
    return results;
}

} // namespace mem_plan
