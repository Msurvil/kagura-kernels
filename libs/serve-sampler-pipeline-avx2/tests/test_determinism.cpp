#include "check.hpp"

#include <array>

using namespace serve_sampler;

int main() {
    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(32768, backend, math);
        SamplerPipeline fresh(32768, backend, math);
        const float uniform[]{0, 0, 0, 0};
        // Known high two bits of the first SplitMix64 outputs.
        const TokenId expected[]{3, 2, 2, 0, 1, 1, 2, 1};
        for (std::uint64_t seed = 0; seed < 8; ++seed) {
            CHECK(pipeline.sample(uniform, {}, seed).token == expected[seed]);
        }

        std::vector<float> logits(32768);
        for (std::size_t i = 0; i < logits.size(); ++i) {
            logits[i] = static_cast<float>((i * 149) % 1223) * 0.002f;
        }
        Parameters p;
        p.temperature = 0.82f;
        p.top_k = 73;
        p.top_p = 0.85;
        p.min_p = 0.05;
        p.repetition_penalty = 1.25f;
        p.frequency_penalty = 0.2f;
        p.presence_penalty = 0.4f;
        const TokenId history[]{3, 11, 11, 24, 2, 1, 32001};
        constexpr auto seed = 0xfedcba9876543210ULL;
        const auto baseline = fresh.sample(logits, p, seed, history);
        test::simplex(fresh.distribution(), baseline, logits.size());
        for (std::uint64_t i = 0; i < 20; ++i) {
            CHECK(pipeline.sample(uniform, {}, i).status == Status::ok);
            CHECK(pipeline.sample(logits, p, seed, history).token == baseline.token);
            test::identical(fresh.distribution(), pipeline.distribution());
        }

        // Draws should also track a non-uniform distribution without bias
        // toward the first or last entry.
        const float weighted[]{0, -1, test::masked, -2};
        std::array<int, 4> histogram{};
        constexpr int draws = 65536;
        for (int i = 0; i < draws; ++i) {
            const auto result = pipeline.sample(weighted, {}, i);
            CHECK(result.token < histogram.size());
            ++histogram[result.token];
        }
        CHECK(histogram[2] == 0);
        for (auto c : pipeline.distribution()) {
            CHECK(std::abs(histogram[c.id] / static_cast<double>(draws) - c.probability) < 0.006);
        }
    });
}
