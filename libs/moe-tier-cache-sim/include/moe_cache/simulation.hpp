// SPDX-License-Identifier: MIT
#pragma once
#include "moe_cache/cache.hpp"

#include <vector>

namespace moe_cache {

using Histogram = std::vector<std::vector<Count>>;
using Allocation = std::vector<Budget>;

Allocation uniform(std::size_t layers, std::size_t experts, Budget total);
Allocation optimize(const Histogram& frequencies, Budget total);

enum class Workload { zipf, shift, prefill_decode, heterogeneous };
inline constexpr std::array workloads{Workload::zipf, Workload::shift,
                                      Workload::prefill_decode, Workload::heterogeneous};
std::string_view name(Workload workload);

struct Shape {
    std::size_t layers{40};
    std::size_t experts{256};
    std::size_t top_k{8};
    std::size_t batch{3};
};

using Route = std::vector<Expert>;
struct Trace {
    std::size_t layers{};
    std::size_t experts{};
    std::vector<Route> routes; // round-major, then layer
    std::size_t rounds() const;
    const Route& at(std::size_t round, std::size_t layer) const;
};

Trace generate(Workload workload, Shape shape, std::size_t rounds, Count seed);
Histogram histogram(const Trace& trace, std::size_t training_rounds);

// Fit adjacent-layer co-activation probabilities on a prefix. Reuse scratch
// across predictions on one thread. There is no last-to-first layer edge.
class Markov {
public:
    Markov(const Trace& trace, std::size_t training_rounds);
    std::size_t predict(std::size_t layer, std::span<const Expert> active,
                        const LayerCache& next, std::span<Expert> output);
    std::size_t layers() const noexcept { return layers_; }
    std::size_t experts() const noexcept { return experts_; }

private:
    std::size_t layers_, experts_;
    std::vector<double> weights_, scores_;
    std::vector<unsigned char> seen_;
};

struct Hardware {
    double expert_mib{6.45};
    double tflops{5.0};      // BF16, two FLOPs per weight per routed token
    double vram_gbs{240.0};
    double h2d_gbs{25.0};
    double nvme_gbs{7.0};
    double overlap{0.85};    // fraction of preceding compute available for DMA

    void validate() const;
    double bytes() const noexcept;
    double compute_ms(std::size_t unique, std::size_t routed) const noexcept;
    double transfer_ms(Count h2d, Count disk) const noexcept;
};

struct Metrics {
    Count rounds{}, vram{}, ram{}, nvme{};
    Count issued{}, useful{}, extra_disk{};
    double compute_ms{}, transfer_ms{}, hidden_ms{};
    Count requests() const noexcept { return vram + ram + nvme; }
    Count h2d() const noexcept { return ram + nvme + (issued - useful); }
    Count disk_reads() const noexcept { return nvme + extra_disk; }
    double ms_per_round() const noexcept;
    double h2d_gib_per_round(const Hardware& hardware) const noexcept;
};

// Simulate the suffix [start_round, rounds) from a cold cache. Speculative
// transfers use transient execution buffers and never update replacement state.
Metrics simulate(const Trace& trace, std::size_t start_round, std::span<const Budget> budgets,
                 Policy policy, const Histogram& frequencies, const Hardware& hardware,
                 Markov* predictor = nullptr, std::size_t depth = 2);

} // namespace moe_cache
