#pragma once

#include "ppl_gate/metrics.hpp"

#include <array>

namespace ppl_gate::detail {

struct Ranked {
    float value;
    std::size_t id;
};

struct Ranking {
    std::array<Ranked, 64> reference;
    std::array<Ranked, 5> candidate;

    void visit(float ref, float cand, std::size_t id);
};

struct Sum {
    double value = 0;
    double error = 0;

    void add(double x) {
        const double corrected = x - error;
        const double next = value + corrected;
        error = (next - value) - corrected;
        value = next;
    }
};

struct Logits {
    std::span<const float> reference;
    std::span<const float> candidate;
    double ref_max;
    double cand_max;
};

struct Pair {
    double ref;
    double cand;
};

struct Divergence {
    double kl;
    double jsd;
};

Divergence scalar_divergence(const Logits& inputs, Pair log_sums, std::size_t begin = 0);

#ifdef PPL_GATE_X86
void rank_blocks(std::span<const float> ref, std::span<const float> cand,
                 Ranking& ranking, std::size_t& position);
Divergence vector_divergence(const Logits& inputs, Pair log_sums);
#endif

}  // namespace ppl_gate::detail
