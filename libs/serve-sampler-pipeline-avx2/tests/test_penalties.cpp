#include "check.hpp"

using namespace serve_sampler;

int main() {
    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(8, backend, math);
        const float scores[]{4, -2, 0, 4, test::masked, -1};
        const TokenId history[]{999, 3, 0, 1, 0, 2, 1, 4};
        Parameters p;
        p.history_window = 6;
        p.repetition_penalty = 2;
        p.frequency_penalty = 0.25f;
        p.presence_penalty = 0.5f;
        p.temperature = 2;
        // Positive / 2, negative * 2, then frequency per occurrence and
        // presence once. Token 3 is just outside the window.
        const double expected[]{1, -5, -0.75, 4, -1};
        const auto result = pipeline.sample(scores, p, 88, history);
        const auto dist = pipeline.distribution();
        test::simplex(dist, result, 6);
        CHECK(dist.size() == 5);
        for (std::size_t i = 0; i < dist.size(); ++i) {
            CHECK(dist[i].id == (i == 4 ? 5 : i));
            const auto log_ratio = std::log(dist[i].probability / dist[3].probability);
            CHECK(std::abs(log_ratio * 2 - (expected[i] - 4)) < 1e-14);
        }
        p.temperature = 0;
        CHECK(pipeline.sample(scores, p, 0, history).token == 3);
        p.history_window = 0;
        CHECK(pipeline.sample(scores, p, 0, history).token == 0);
        p.history_window = 100;
        CHECK(pipeline.sample(scores, p, 0, history).status == Status::invalid_history);
        CHECK(pipeline.sample(scores, p, 0).token == 0);

        p.frequency_penalty = -1;
        p.presence_penalty = -0.5f;
        const TokenId repeated[]{1, 1, 1, 1, 1, 1, 1, 1};
        CHECK(pipeline.sample(scores, p, 0, repeated).token == 1);
        const TokenId one[]{1};
        CHECK(pipeline.sample(scores, p, 0, one).token == 0);
        CHECK(scores[0] == 4 && scores[1] == -2);

        const float extreme[]{-std::numeric_limits<float>::max(), test::masked};
        const TokenId ids[]{1, 0};
        p.repetition_penalty = std::numeric_limits<float>::max();
        CHECK(pipeline.sample(extreme, p, 0, ids).token == 0);
    });
}
