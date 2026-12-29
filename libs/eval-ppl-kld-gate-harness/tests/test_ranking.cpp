#include "check.hpp"
#include "ppl_gate/metrics.hpp"

#include <array>

int main() {
    std::array<float, 10> a{9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    std::array<float, 10> b{8, 9, 7, 6, 5, 4, 3, 2, 1, 0};
    auto order = ppl_gate::evaluate(a, b, 1);
    test::require(order.top1_flip && !order.top5_flip);
    test::near(order.top5_overlap, 1);
    b = {9, 8, 7, 6, 4, 5, 3, 2, 1, 0};
    auto one = ppl_gate::evaluate(a, b, 2);
    test::require(!one.top1_flip && one.top5_flip);
    test::near(one.top5_overlap, 0.8);
    b = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto disjoint = ppl_gate::evaluate(a, b, 3);
    test::require(disjoint.top1_flip && disjoint.top5_flip);
    test::near(disjoint.top5_overlap, 0);

    // All reference tokens tie. The selected supports must be ids [0,5) and [0,64).
    std::array<float, 65> tied{}, candidate{};
    candidate[64] = 8;
    auto outside = ppl_gate::evaluate(tied, candidate, 64);
    test::near(outside.top64_kl, 0);
    test::near(outside.full_kl, std::log((64 + std::exp(8.0)) / 65) - 8.0 / 65);
    test::near(outside.candidate_nll, std::log(1 + 64 / std::exp(8.0)));
    test::near(outside.top5_overlap, 0.8);
    test::require(outside.top1_flip);
    candidate[63] = 2;
    auto inside = ppl_gate::evaluate(tied, candidate, 0);
    test::near(inside.top64_kl, std::log((63 + std::exp(2.0)) / 64) - 2.0 / 64);
    test::near(inside.top5_overlap, 0.6);

    // Force a late replacement at the cutoff. Token 63 must now be outside.
    tied[64] = 3;
    candidate = tied;
    candidate[63] = 4;
    auto replaced = ppl_gate::evaluate(tied, candidate, 0);
    test::near(replaced.top64_kl, 0);
    test::require(replaced.full_kl > 0 && replaced.top1_flip);
}
