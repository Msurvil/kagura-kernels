#include "support.hpp"

#include <limits>

int main() {
    dsna::ProposalArbiter arbiter;
    test::Draft draft;
    const auto p = arbiter.propose({}, 4, 0.5, draft);
    CHECK(test::close(p.expected_accepted, 0.5 + 0.25 + 0.125 + 0.0625));
    const dsna::Token truth[]{80, 81, 90, 83};
    arbiter.observe(p, truth);
    auto rates = arbiter.rates({}, 0.5);
    CHECK(test::close(rates.neural, 0.6));
    CHECK(rates.neural_trials == 1 && rates.suffix_trials == 0);
    CHECK(test::close(arbiter.rates({}, 0.5, 2).neural, 0.4));
    CHECK(arbiter.rates({}, 0.5, 3).neural_trials == 0);
    CHECK(arbiter.rates({}, 0.499).neural_trials == 0);
    CHECK(arbiter.rates({}, 0.624).neural_trials == 1);
    CHECK(arbiter.rates({}, 0.625).neural_trials == 0);
    const auto learned = arbiter.propose({}, 4, 0.5, draft);
    CHECK(test::close(learned.expected_accepted, 0.6 + 0.36 + 0.144 + 0.072));

    const dsna::Candidate matches[]{test::candidate(16, 6)};
    const auto initial = arbiter.propose(matches, 6, 0.5, draft);
    CHECK(initial.mode == dsna::Mode::SuffixOnly);
    CHECK(test::close(arbiter.rates(matches[0], 0.5).suffix, 0.96));
    for (int i = 0; i < 600; ++i) {
        const auto proposal = arbiter.propose(matches, 6, 0.5, draft);
        arbiter.observe(proposal, truth);
    }
    rates = arbiter.rates(matches[0], 0.5);
    CHECK(rates.suffix_trials <= 256 && rates.suffix_trials > 128);
    CHECK(rates.suffix < 0.04 && rates.neural > 0.95);
    CHECK(arbiter.rates(matches[0], 0.5, 1).suffix_trials == 0);
    CHECK(arbiter.rates(test::candidate(15, 6), 0.5).suffix_trials == 0);
    CHECK(arbiter.propose(matches, 6, 0.5, draft).mode == dsna::Mode::NeuralOnly);
    arbiter.reset();
    CHECK(arbiter.rates(matches[0], 0.5).suffix_trials == 0);
    CHECK(arbiter.telemetry().steps == 0);
    CHECK(arbiter.propose(matches, 6, 0.5, draft).mode == dsna::Mode::SuffixOnly);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(test::close(arbiter.rates({}, nan).neural, 0.5));
    CHECK(test::close(arbiter.rates({}, -7).neural, 0));
    CHECK(test::close(arbiter.rates({}, 9).neural, 1));
    CHECK(arbiter.rates({}, 0.7, 32).neural_trials == 0);
    const dsna::ProposalArbiter invalid({-1, 1, nan, 0});
    CHECK(test::close(invalid.costs().verify_ns, dsna::Costs{}.verify_ns));
}
