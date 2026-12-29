#include "trace.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

namespace dm = draft_markov;
using Clock = std::chrono::steady_clock;

void require(bool valid) {
    if (!valid) {
        std::fputs("Invalid benchmark step\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

struct Run {
    Clock::duration lookup{};
    Clock::duration full{};
    Clock::duration candidates{};
    trace::Quality baseline;
    trace::Quality boosted;
    double candidate_sum = 0;
};

Run replay(dm::Token vocabulary) {
    Run run;
    std::vector<float> logits(vocabulary, -16.0f);
    std::vector<float> probabilities(vocabulary);
    std::array<dm::Token, 128> ids{};
    std::iota(ids.begin(), ids.end(), 0u);
    std::array<float, 128> shortlist{};
    const dm::LogitBooster baseline({.beta = 0});
    for (const auto& sample : {trace::code, trace::records}) {
        const trace::Draft draft(sample.training);
        dm::TransitionCounter counter(trace::config(vocabulary));
        dm::LogitBooster booster;
        const auto uniform = counter.lookup();
        for (int pass = 0; pass < 8; ++pass) {
            counter.reset_context();
            unsigned char last = 0;
            for (unsigned char target : sample.text) {
                draft.predict(last, logits);
                require(baseline.boost(logits, probabilities, uniform));
                run.baseline.record(probabilities, target);

                const auto start = Clock::now();
                const auto bias = counter.lookup();
                const auto middle = Clock::now();
                require(booster.boost(logits, probabilities, bias));
                const auto end = Clock::now();
                run.lookup += middle - start;
                run.full += end - start;
                run.boosted.record(probabilities, target);

                const auto candidate_start = Clock::now();
                require(booster.boost(std::span<const float>(logits).first(ids.size()), shortlist,
                                      bias, nullptr, ids));
                run.candidates += Clock::now() - candidate_start;
                run.candidate_sum += shortlist[target];

                require(booster.learn(bias, probabilities, target));
                require(counter.accept(target));
                last = target;
            }
        }
    }
    require(run.candidate_sum > 0.0);
    return run;
}

double mean_ns(Clock::duration elapsed, std::size_t steps) {
    return std::chrono::duration<double, std::nano>(elapsed).count() / steps;
}

} // namespace

int main() {
    const dm::TransitionCounter counter(trace::config(32768));
    std::printf("backend=%s storage=%zu bytes, 8 passes/trace, median full time of 3 runs\n",
                dm::LogitBooster().uses_avx2() ? "AVX2" : "scalar", counter.stats().storage_bytes);
    std::puts("Latency in ns/step. Full = lookup + boost. K128 = candidate boost only.");
    std::puts("Top-1 and expected one-hot acceptance in %, deltas in percentage points.");
    std::puts("V       steps   lookup      full     K128    steps/s  Mlogits/s   "
              "top1-base  boosted   delta   acc-base  boosted   delta");
    for (dm::Token vocabulary : {32768, 65536, 131072}) {
        std::array<Run, 3> results{};
        for (auto& result : results) {
            result = replay(vocabulary);
        }
        std::sort(results.begin(), results.end(),
                  [](const Run& a, const Run& b) { return a.full < b.full; });
        const auto& run = results[1];
        const auto steps = run.boosted.steps;
        const double full = mean_ns(run.full, steps);
        const double before = run.baseline.accuracy() * 100;
        const double after = run.boosted.accuracy() * 100;
        const double accepted_before = run.baseline.acceptance() * 100;
        const double accepted_after = run.boosted.acceptance() * 100;
        std::printf("%-7u %5zu %8.1f %9.1f %8.1f %10.0f %10.1f %11.2f %8.2f %+7.2f "
                    "%10.2f %8.2f %+7.2f\n",
                    static_cast<unsigned>(vocabulary), steps, mean_ns(run.lookup, steps), full,
                    mean_ns(run.candidates, steps), 1e9 / full, vocabulary * 1e3 / full,
                    before, after, after - before, accepted_before, accepted_after,
                    accepted_after - accepted_before);
    }
}
