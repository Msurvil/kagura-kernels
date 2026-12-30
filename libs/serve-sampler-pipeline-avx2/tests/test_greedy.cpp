#include "check.hpp"

using namespace serve_sampler;

int main() {
    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(152064, backend, math);
        Parameters p;
        p.temperature = 0;
        p.top_k = 2;
        p.top_p = 0.1;
        p.min_p = 1;
        for (std::size_t n : {1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 32768, 131072, 152064}) {
            std::vector<float> logits(n, test::masked);
            logits.back() = -std::numeric_limits<float>::max();
            CHECK(pipeline.sample(logits, p, 0).token == n - 1);
            logits.back() = 0.0f;
            for (std::size_t i = n; i > 0; --i) {
                if (i > 32 && i < n - 2) {
                    continue;
                }
                logits[i - 1] = -0.0f;
                const auto s = pipeline.sample(logits, p, i);
                CHECK(s.status == Status::ok);
                CHECK(s.token == i - 1);
                CHECK(pipeline.distribution().size() == 1);
                CHECK(pipeline.distribution()[0].id == i - 1);
                CHECK(pipeline.distribution()[0].probability == 1);
            }
        }

        const float logits[]{3, 2, 1, 1, 0, 4, -3, -4, 3, 4};
        const TokenId history[]{5, 9, 5};
        p.repetition_penalty = 2;
        CHECK(pipeline.sample(logits, p, 42, history).token == 0);
        p.history_window = 1;
        CHECK(pipeline.sample(logits, p, 42, history).token == 9);
        p.temperature = 1;
        p.top_k = 1;
        CHECK(pipeline.sample(logits, p, 42).token == 5);
    });
}
