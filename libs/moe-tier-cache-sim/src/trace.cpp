// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace moe_cache {
namespace {
using Index = std::size_t;

Index product(Index a, Index b) {
    if (a != 0 && b > std::numeric_limits<Index>::max() / a) {
        throw std::length_error("dimension overflow");
    }
    return a * b;
}

void check_budget(Index layers, Index experts, Budget total) {
    const auto slots = product(layers, experts);
    if (layers == 0 || total.vram > slots || total.ram > slots - total.vram) {
        throw std::invalid_argument("infeasible total budget");
    }
}

// Round an engine output to the same 53-bit grid on every standard library.
double sample(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

class Zipf {
public:
    Zipf(Index n, double exponent) : cumulative_(n) {
        double sum = 0;
        for (Index i = 0; i < n; ++i) {
            sum += std::pow(static_cast<double>(i + 1), -exponent);
            cumulative_[i] = sum;
        }
    }
    Index draw(std::mt19937_64& rng) const {
        const double x = sample(rng) * cumulative_.back();
        const auto it = std::lower_bound(cumulative_.begin(), cumulative_.end(), x);
        return static_cast<Index>(it - cumulative_.begin());
    }

private:
    std::vector<double> cumulative_;
};

// Return a compact copy of a training route. Multiple tokens in a batch
// activating the same expert count as one observation.
void distinct(const Route& route, std::vector<unsigned char>& seen, Route& out) {
    out.clear();
    for (const auto id : route) {
        if (id >= seen.size()) throw std::out_of_range("training expert ID");
        if (!seen[id]) {
            seen[id] = 1;
            out.push_back(id);
        }
    }
    for (const auto id : out) seen[id] = 0;
}

} // namespace

Allocation uniform(Index layers, Index experts, Budget total) {
    check_budget(layers, experts, total);
    Allocation result(layers, Budget{total.vram / layers, total.ram / layers});
    const auto extra = total.vram % layers;
    for (Index i = 0; i < extra; ++i) ++result[i].vram;
    // Continue the round robin so the two remainders cannot overfill a layer.
    for (Index i = 0; i < total.ram % layers; ++i) ++result[(i + extra) % layers].ram;
    return result;
}

Allocation optimize(const Histogram& frequencies, Budget total) {
    const auto layers = frequencies.size();
    const auto experts = frequencies.empty() ? 0 : frequencies.front().size();
    check_budget(layers, experts, total);
    struct Marginal {
        Count benefit;
        Index layer, rank;
    };
    std::vector<Marginal> marginal;
    marginal.reserve(product(layers, experts));
    for (Index l = 0; l < layers; ++l) {
        if (frequencies[l].size() != experts) throw std::invalid_argument("ragged histogram");
        for (const auto benefit : frequencies[l]) marginal.push_back({benefit, l, 0});
    }
    // Equal-frequency slots are distributed round-robin across layers.
    std::sort(marginal.begin(), marginal.end(), [](const Marginal& a, const Marginal& b) {
        if (a.benefit != b.benefit) return a.benefit > b.benefit;
        return a.layer < b.layer;
    });
    for (Index i = 1; i < marginal.size(); ++i) {
        const auto& last = marginal[i - 1];
        if (last.benefit == marginal[i].benefit && last.layer == marginal[i].layer) {
            marginal[i].rank = last.rank + 1;
        }
    }
    std::sort(marginal.begin(), marginal.end(), [](const Marginal& a, const Marginal& b) {
        if (a.benefit != b.benefit) return a.benefit > b.benefit;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer < b.layer;
    });
    // Global top H and top H+W are nested, so both prefix objectives
    // attain their (independent) upper bounds simultaneously.
    Allocation result(layers);
    for (Index i = 0; i < total.vram; ++i) ++result[marginal[i].layer].vram;
    for (Index i = total.vram; i < total.vram + total.ram; ++i) ++result[marginal[i].layer].ram;
    return result;
}

std::string_view name(Workload workload) {
    switch (workload) {
    case Workload::zipf: return "Zipf";
    case Workload::shift: return "Shift";
    case Workload::prefill_decode: return "Prefill-Decode";
    case Workload::heterogeneous: return "Heterogeneous";
    }
    throw std::invalid_argument("unknown workload");
}

Index Trace::rounds() const {
    if (layers == 0 || routes.size() % layers != 0) throw std::invalid_argument("invalid trace");
    return routes.size() / layers;
}

const Route& Trace::at(Index round, Index layer) const {
    if (layer >= layers || round >= rounds()) throw std::out_of_range("trace position");
    return routes[round * layers + layer];
}

Trace generate(Workload workload, Shape shape, Index rounds, Count seed) {
    (void)name(workload);
    const auto [layers, n, k, batch] = shape;
    if (layers == 0 || n == 0 || k > n || batch < 1 || batch > 5) {
        throw std::invalid_argument("invalid workload shape");
    }
    std::mt19937_64 rng(seed);
    Trace trace{layers, n, {}};
    trace.routes.reserve(product(rounds, layers));
    std::vector<Route> mapping(layers, Route(n));
    for (auto& permutation : mapping) {
        std::iota(permutation.begin(), permutation.end(), Index{0});
        for (Index i = n; i > 1; --i) {
            std::swap(permutation[i - 1], permutation[static_cast<Index>(rng() % i)]);
        }
    }
    const Zipf steady(n, 1.10), peaked(n, 1.65), broad(n, 0.65), decode(n, 1.35);
    std::vector<unsigned char> used(n);
    Route previous, ranks;
    for (Index round = 0; round < rounds; ++round) {
        const bool burst = workload == Workload::prefill_decode;
        const bool prefill = round % 64 < 12;
        const Index m = burst ? (prefill ? 5U : 1U) : batch;
        const auto offset = workload == Workload::shift ? (round / 64 % 3) * (n / 3) : 0;
        for (Index l = 0; l < layers; ++l) {
            const auto& distribution = burst ? (prefill ? broad : decode) :
                workload == Workload::heterogeneous ? (l < layers / 2 ? peaked : broad) : steady;
            auto& route = trace.routes.emplace_back();
            route.reserve(product(m, k));
            ranks.clear();
            for (Index token = 0; token < m; ++token) {
                const auto begin = ranks.size();
                // Preserve some latent ranks, with independent expert labels
                // in every layer. The predictor only observes those labels.
                if (l > 0) {
                    for (Index j = begin; j < begin + k; ++j) {
                        if (sample(rng) < 0.72) {
                            used[previous[j]] = 1;
                            ranks.push_back(previous[j]);
                        }
                    }
                }
                while (ranks.size() < begin + k) {
                    Index rank = distribution.draw(rng);
                    for (Index tries = 0; used[rank] && tries < 32; ++tries) {
                        rank = distribution.draw(rng);
                    }
                    while (used[rank]) rank = (rank + 1) % n;
                    used[rank] = 1;
                    ranks.push_back(rank);
                }
                for (Index j = begin; j < begin + k; ++j) {
                    used[ranks[j]] = 0;
                    route.push_back(mapping[l][(ranks[j] + offset) % n]);
                }
            }
            previous.swap(ranks);
        }
    }
    return trace;
}

Histogram histogram(const Trace& trace, Index training_rounds) {
    if (training_rounds > trace.rounds()) throw std::invalid_argument("invalid training prefix");
    Histogram result(trace.layers, std::vector<Count>(trace.experts));
    std::vector<unsigned char> seen(trace.experts);
    Route ids;
    for (Index r = 0; r < training_rounds; ++r) {
        for (Index l = 0; l < trace.layers; ++l) {
            distinct(trace.at(r, l), seen, ids);
            for (auto id : ids) ++result[l][id];
        }
    }
    return result;
}

Markov::Markov(const Trace& trace, Index training_rounds)
    : layers_(trace.layers), experts_(trace.experts) {
    if (training_rounds > trace.rounds()) throw std::invalid_argument("invalid training prefix");
    const auto rows = product(layers_ - 1, experts_);
    weights_.resize(product(rows, experts_));
    scores_.resize(experts_);
    seen_.resize(experts_);
    std::vector<Count> support(rows);
    Route current, next;
    for (Index r = 0; r < training_rounds; ++r) {
        distinct(trace.at(r, 0), seen_, current);
        for (Index l = 0; l + 1 < layers_; ++l) {
            distinct(trace.at(r, l + 1), seen_, next);
            for (auto src : current) {
                const auto row = l * experts_ + src;
                ++support[row];
                for (auto dst : next) ++weights_[row * experts_ + dst];
            }
            current.swap(next);
        }
    }
    for (Index row = 0; row < rows; ++row) {
        for (Index j = 0; j < experts_; ++j) {
            weights_[row * experts_ + j] /= static_cast<double>(support[row]) + 2.0;
        }
    }
}

Index Markov::predict(Index layer, std::span<const Expert> active, const LayerCache& next,
                      std::span<Expert> output) {
    if (layer >= layers_ || next.experts() != experts_) throw std::invalid_argument("Markov shape");
    if (layer == layers_ - 1 || output.empty()) return 0;
    std::fill(scores_.begin(), scores_.end(), 0.0);
    for (auto src : active) {
        if (src >= experts_) throw std::out_of_range("prediction expert ID");
    }
    for (auto src : active) {
        if (seen_[src]) continue;
        seen_[src] = 1;
        const auto start = (layer * experts_ + src) * experts_;
        for (Index j = 0; j < experts_; ++j) {
            scores_[j] = std::max(scores_[j], weights_[start + j]);
        }
    }
    for (auto src : active) seen_[src] = 0;

    Index count = 0;
    for (Index j = 0; j < experts_; ++j) {
        if (scores_[j] < 0.60 || next.locate(j).tier == Tier::vram) continue;
        // Insertion into a short caller-owned top-k, stable for equal scores.
        Index pos = count;
        while (pos > 0 && scores_[output[pos - 1]] < scores_[j]) {
            if (pos < output.size()) output[pos] = output[pos - 1];
            --pos;
        }
        if (pos < output.size()) {
            output[pos] = j;
            count = std::min(count + 1, output.size());
        }
    }
    return count;
}

} // namespace moe_cache
