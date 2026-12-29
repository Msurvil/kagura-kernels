#include "test_support.hpp"
#include "../bench/trace.hpp"

int main() {
    constexpr dm::Token vocabulary = 32768;
    std::vector<float> logits(vocabulary, -16.0f);
    std::vector<float> output(vocabulary);
    for (const auto& sample : {trace::code, trace::records}) {
        const trace::Draft draft(sample.training);
        dm::TransitionCounter counter(trace::config(vocabulary));
        dm::LogitBooster baseline({.beta = 0});
        dm::LogitBooster booster;
        trace::Quality before, after;
        for (int iteration = 0; iteration < 8; ++iteration) {
            counter.reset_context();
            unsigned char last = 0;
            for (unsigned char target : sample.text) {
                draft.predict(last, logits);
                const auto bias = counter.lookup();
                CHECK(baseline.boost(logits, output, bias));
                before.record(output, target);
                CHECK(booster.boost(logits, output, bias));
                after.record(output, target);
                CHECK(booster.learn(bias, output, target));
                CHECK(counter.accept(target));
                last = target;
            }
        }
        std::printf("%s top-1 %.4f -> %.4f, acceptance %.4f -> %.4f\n", sample.name.data(),
                    before.accuracy(), after.accuracy(), before.acceptance(), after.acceptance());
        CHECK(after.accuracy() - before.accuracy() > 0.10);
        CHECK(after.acceptance() - before.acceptance() > 0.10);
    }
}
