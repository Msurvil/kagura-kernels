#include "support.hpp"

double entropy(double p) { return -p * std::log(p) - (1 - p) * std::log(1 - p); }

int main() {
    const rg::ProbeSuite suite({binary()});
    const auto base = suite.evaluate(0).summary.worst;
    CHECK(base.kl == 0 && base.jsd == 0 && base.perplexity_ratio == 1);
    CHECK(base.top1_preserve == 1 && base.top5_overlap == 1 && base.target_shift == 0);

    const auto m = suite.evaluate(std::log(3.0), rg::Backend::scalar).summary.worst;
    // P = (1/2, 1/2), Q = (1/4, 3/4).
    close_to(m.kl, 0.5 * std::log(4.0 / 3));
    close_to(m.jsd, entropy(0.375) - (entropy(0.5) + entropy(0.25)) / 2);
    close_to(m.target_shift, std::log(1.5));
    close_to(m.perplexity_ratio, 2);
    CHECK(m.top1_flip_rate() == 1 && m.top5_flip_rate() == 0);

    const rg::ProbeSuite ranks({{"math", 7, {7, 6, 5, 4, 3, 2, 1}, {0, 0, 0, 0, 0, 8, 8},
                                {{0, 5}}}});
    const auto changed = ranks.evaluate(1).summary.worst;
    CHECK(changed.top1_preserve == 0);
    close_to(changed.top5_overlap, 3.0 / 5);
    close_to(changed.top5_flip_rate(), 0.4);

    // Ties at both cutoffs retain the lower token index.
    const rg::ProbeSuite ties({{"ties", 6, {0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 1}, {{0, 1}}}});
    const auto t = ties.evaluate(1).summary.worst;
    CHECK(t.top1_preserve == 0 && t.top5_overlap == 0.8);
}
