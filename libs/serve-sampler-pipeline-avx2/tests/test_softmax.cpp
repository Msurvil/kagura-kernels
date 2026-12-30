#include "check.hpp"

#include <algorithm>

using namespace serve_sampler;

int main() {
    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(152064, backend, math);
        Parameters p;
        auto check_weights = [&](std::span<const float> scores) {
            const auto s = pipeline.sample(scores, p, 900);
            const auto dist = pipeline.distribution();
            test::simplex(dist, s, scores.size());
            const double maximum = *std::max_element(scores.begin(), scores.end());
            std::size_t pos = 0;
            const double max_p = std::max_element(dist.begin(), dist.end(),
                [](Candidate a, Candidate b) { return a.probability < b.probability; })->probability;
            for (std::size_t i = 0; i < scores.size(); ++i) {
                const double scaled = (scores[i] - maximum) / p.temperature;
                const double expected = std::exp(scaled) * max_p;
                const double actual = pos < dist.size() && dist[pos].id == i
                    ? dist[pos++].probability : 0.0;
                CHECK(std::abs(expected - actual) <=
                      1e-15 * expected + 2 * std::numeric_limits<double>::denorm_min());
            }
            CHECK(pos == dist.size());
        };

        std::vector<float> scores(152064, 123.5f);
        check_weights(scores);
        CHECK(pipeline.distribution().size() == scores.size());
        CHECK(pipeline.distribution()[0].probability == 1.0 / scores.size());

        // Exercise the exponential across normal and subnormal ranges.
        for (std::size_t i = 0; i < scores.size(); ++i) {
            scores[i] = -static_cast<float>(i) / 193.0f;
        }
        check_weights(scores);
        p.temperature = 0.113f;
        check_weights(scores);
        p.temperature = 13;
        check_weights(scores);

        constexpr float limit = std::numeric_limits<float>::max();
        const float extremes[]{-limit, 0, limit, test::masked, limit, limit / 2, -limit};
        p.temperature = limit;
        check_weights(extremes);
        CHECK(pipeline.distribution().size() == 6);
        p.temperature = std::numeric_limits<float>::denorm_min();
        check_weights(extremes);
        CHECK(pipeline.distribution().size() == 2);
        const float tiny[]{0, -p.temperature, -2 * p.temperature, -3 * p.temperature};
        check_weights(tiny);

        // Ties must stay equal even when they span a partial SIMD block.
        p.temperature = 1;
        for (int i = 1; i <= 128; ++i) {
            const float x = -i / 32.0f;
            const float tied[]{0, x, x, x, x, x, x};
            check_weights(tied);
            const auto dist = pipeline.distribution();
            CHECK(dist[1].probability == dist[6].probability);
        }

        const float base[]{2, 4, -1, 6, -9, 2, 0};
        const float shifted[]{1002, 1004, 999, 1006, 991, 1002, 1000};
        p.temperature = 0.7f;
        check_weights(base);
        const auto first = pipeline.distribution();
        const std::vector<Candidate> saved(first.begin(), first.end());
        check_weights(shifted);
        test::identical(saved, pipeline.distribution());
    });
}
