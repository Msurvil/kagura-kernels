#include "support.hpp"

#include <random>

namespace test {
using namespace mem_plan;

struct Choice {
    Bytes device, disk, slot;
    double local, misses, kl;
    Bytes transfer;
};

// Intentionally enumerate even redundant FP8 splits and partially empty caches.
std::vector<Choice> choices(const Problem& p, const Layer& l) {
    const auto& r = p.request;
    const double read = 1e6 / GiB / p.hardware.vram_gib_s;
    std::vector<Choice> result;
    for (unsigned w = 0; w < 4; ++w) {
        const Bytes weight = test::size_at(l.weight_params, Precision(w));
        for (unsigned t = 0; t < 4; ++t) {
            const Bytes tail = test::size_at(l.expert_params, Precision(t));
            for (unsigned core = 0; core <= l.experts; ++core) {
                const Bytes resident = core * l.expert_params;
                const double hot = std::pow(double(core) / l.experts, l.sensitivity.rank_exponent);
                for (unsigned d = r.min_dyn_slots; d + core <= l.experts; ++d) {
                    const double hit = std::pow(double(core + d) / l.experts, l.sensitivity.rank_exponent);
                    const double local = read * (weight + l.active_experts *
                        (hot * l.expert_params + (1 - hot) * tail));
                    const double kl = l.sensitivity.weights * r.kl[w] +
                        l.sensitivity.experts * (hot * r.kl[0] + (1 - hot) * r.kl[t]);
                    result.push_back({weight + resident + d * tail, resident + (l.experts - core) * tail,
                                      core ? l.expert_params : tail, local,
                                      (1 - hit) * l.active_experts, kl, tail});
                }
            }
        }
    }
    return result;
}

double exhaustive(const Problem& p) {
    const auto& [model, h, r, stages] = p;
    const auto left = test::choices(p, model.layers[0]);
    const auto right = test::choices(p, model.layers[1]);
    const unsigned n = model.layers[0].experts + model.layers[1].experts;
    double best = std::numeric_limits<double>::infinity();
    for (const auto& a : left) for (const auto& b : right) {
        if (a.disk + b.disk > h.nvme_total) continue;
        const Bytes width = std::max(a.slot, b.slot);
        for (auto s : stages) {
            if (a.device + b.device + s.buffers * width > h.vram_total) continue;
            for (unsigned u = 0; u <= n; ++u) {
                if ((u + s.buffers) * width > h.pinned_limit) break;
                for (unsigned v = 0; v + u <= n; ++v) {
                    if ((u + v + s.buffers) * width > h.ram_total) break;
                    const double pinned = std::pow(double(u) / n, r.host_rank_exponent);
                    const double ram = std::pow(double(u + v) / n, r.host_rank_exponent);
                    const double seconds = pinned / h.pinned_gib_s + (ram - pinned) / h.pageable_gib_s
                                         + (1 - ram) / h.nvme_gib_s;
                    const double stalls = seconds * 1e6 / GiB * (a.misses * a.transfer + b.misses * b.transfer)
                                        + (1 - ram) * h.nvme_read_us * (a.misses + b.misses);
                    const double cost = r.base_decode_us + a.local + b.local +
                        s.exposed_fraction * stalls + r.kl_penalty_us * (a.kl + b.kl);
                    best = std::min(best, cost);
                }
            }
        }
    }
    return best;
}
} // namespace test

int main() {
    using namespace mem_plan;
    std::mt19937 rng(127);
    Solver solver;
    int feasible = 0;
    for (unsigned i = 0; i < 90; ++i) {
        Problem p;
        p.model.layers = {{17923, 0, 2, 16384, 1, {1, 0.3, 0.7}},
                          {31077, 0, 3, 23041, 2, {0.25, 1, 0.4}}};
        p.request.min_dyn_slots = i % 3;
        p.request.kl_penalty_us = double(1 + rng() % 800);
        p.request.kl[0] = (i % 5) * 0.0001;
        p.hardware = {15000 + rng() % 110000, 5000 + rng() % 125000,
                      17000 + rng() % 98000, 0, 0, 5000 + rng() % 60000};
        p.staging = {{1, 1}, {2, 0.55}};
        const double best = test::exhaustive(p);
        const auto& result = solver.solve(p);
        CHECK(result.feasible() == std::isfinite(best));
        if (result.feasible()) {
            ++feasible;
            test::verify(p, result);
            CHECK(test::close(result.objective_us, best));
        }
    }
    CHECK(feasible > 60);
}
