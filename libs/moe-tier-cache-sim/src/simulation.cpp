// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace moe_cache {

void Hardware::validate() const {
    for (double v : {expert_mib, tflops, vram_gbs, h2d_gbs, nvme_gbs}) {
        if (!std::isfinite(v) || v <= 0.0) throw std::invalid_argument("invalid hardware rate or size");
    }
    if (!std::isfinite(overlap) || overlap < 0 || overlap > 1) {
        throw std::invalid_argument("overlap must be in [0,1]");
    }
    for (double t : {transfer_ms(1, 0), transfer_ms(0, 1), transfer_ms(1, 1), compute_ms(1, 1)}) {
        if (!std::isfinite(t) || t <= 0) throw std::invalid_argument("unrepresentable hardware time");
    }
}

double Hardware::bytes() const noexcept { return expert_mib * 1048576.0; }

double Hardware::compute_ms(std::size_t unique, std::size_t routed) const noexcept {
    // One BF16 weight contributes two floating-point operations per token.
    const auto arithmetic = static_cast<double>(routed) * bytes() / (tflops * 1e9);
    const auto reads = static_cast<double>(unique) * bytes() / (vram_gbs * 1e6);
    return std::max(arithmetic, reads);
}

double Hardware::transfer_ms(Count h2d, Count disk) const noexcept {
    return bytes() / 1e6 * (static_cast<double>(h2d) / h2d_gbs + static_cast<double>(disk) / nvme_gbs);
}

double Metrics::ms_per_round() const noexcept {
    return rounds ? (compute_ms + transfer_ms - hidden_ms) / static_cast<double>(rounds) : 0;
}
double Metrics::h2d_gib_per_round(const Hardware& hardware) const noexcept {
    return rounds ? static_cast<double>(h2d()) * hardware.expert_mib /
                    (1024.0 * static_cast<double>(rounds)) : 0;
}

Metrics simulate(const Trace& trace, std::size_t start_round, std::span<const Budget> budgets,
                 Policy policy, const Histogram& frequencies, const Hardware& hardware,
                 Markov* predictor, std::size_t depth) {
    hardware.validate();
    const auto rounds = trace.rounds();
    if (start_round > rounds || budgets.size() != trace.layers || frequencies.size() != trace.layers ||
        (predictor && (predictor->layers() != trace.layers || predictor->experts() != trace.experts))) {
        throw std::invalid_argument("inconsistent simulation dimensions");
    }
    std::vector<LayerCache> caches;
    caches.reserve(trace.layers);
    for (std::size_t l = 0; l < trace.layers; ++l) {
        if (frequencies[l].size() != trace.experts) throw std::invalid_argument("histogram width");
        caches.emplace_back(trace.experts, budgets[l], policy, frequencies[l]);
    }

    Route staged(predictor ? std::min(depth, trace.experts) : 0);
    std::vector<Tier> pending(trace.experts, Tier::vram); // vram means no pending copy
    std::size_t outstanding = 0;
    Metrics result;
    result.rounds = rounds - start_round;
    for (auto r = start_round; r < rounds; ++r) {
        for (std::size_t l = 0; l < trace.layers; ++l) {
            const auto& route = trace.at(r, l);
            const auto hits = caches[l].access(route);
            result.vram += hits.vram;
            result.ram += hits.ram;
            result.nvme += hits.nvme;
            const auto compute = hardware.compute_ms(hits.unique(), route.size());
            result.compute_ms += compute;
            if (!predictor || staged.empty()) continue;

            // Each issued read is provisionally redundant. A demand consumes
            // its staged copy exactly once even if multiple tokens use it.
            if (outstanding) {
                for (auto id : route) {
                    if (pending[id] == Tier::vram) continue;
                    ++result.useful;
                    if (pending[id] == Tier::nvme) --result.extra_disk;
                    pending[id] = Tier::vram;
                }
                for (std::size_t i = 0; i < outstanding; ++i) pending[staged[i]] = Tier::vram;
                outstanding = 0;
            }
            if (l + 1 == trace.layers) continue;
            const auto& next = caches[l + 1];
            outstanding = predictor->predict(l, route, next, staged);
            Count from_disk = 0;
            for (std::size_t i = 0; i < outstanding; ++i) {
                const auto id = staged[i];
                pending[id] = next.locate(id).tier;
                if (pending[id] == Tier::nvme) ++from_disk;
            }
            result.issued += outstanding;
            result.extra_disk += from_disk;
            result.hidden_ms += std::min(compute * hardware.overlap,
                                         hardware.transfer_ms(outstanding, from_disk));
        }
    }
    result.transfer_ms = hardware.transfer_ms(result.h2d(), result.disk_reads());
    if (!std::isfinite(result.compute_ms + result.transfer_ms)) {
        throw std::overflow_error("simulation time overflow");
    }
    return result;
}

} // namespace moe_cache
