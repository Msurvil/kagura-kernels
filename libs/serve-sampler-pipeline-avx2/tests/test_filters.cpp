#include "check.hpp"

#include <initializer_list>

using namespace serve_sampler;

int main() {
    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(64, backend, math);
        Parameters p;
        auto expect_ids = [&](std::span<const float> scores, std::initializer_list<TokenId> ids) {
            const auto s = pipeline.sample(scores, p, 123);
            const auto dist = pipeline.distribution();
            test::simplex(dist, s, scores.size());
            CHECK(dist.size() == ids.size());
            std::size_t i = 0;
            for (auto id : ids) {
                CHECK(dist[i++].id == id);
            }
        };

        const float tied[]{2, 3, 7, 7, 7, -2, 1, 7, 8, 8, 9, 8, 7, 9, 9, 9, 9, 9};
        p.top_k = 8;
        expect_ids(tied, {10, 13, 14, 15, 16, 17, 8, 9});
        p.top_k = 3;
        expect_ids(tied, {10, 13, 14});
        p.top_p = 0;
        expect_ids(tied, {10});
        p.top_p = 0.75;
        expect_ids(tied, {10, 13, 14});
        p.top_k = 4;
        p.top_p = 0.5;
        expect_ids(tied, {10, 13});
        p.top_p = std::nextafter(0.5, 1.0);
        expect_ids(tied, {10, 13, 14});

        const float scores[]{0, -0.5f, -1, -1.5f};
        p = {};
        p.min_p = 0.35;
        expect_ids(scores, {0, 1, 2});
        p.top_p = 0.47;
        expect_ids(scores, {0});
        p.min_p = 0;
        expect_ids(scores, {0, 1});
        p.top_p = 1;
        p.temperature = 0.5f;
        p.min_p = 0.35;
        expect_ids(scores, {0, 1});
        if (math == Math::exact) {
            p.min_p = std::exp(-1.0);
            expect_ids(scores, {0, 1});
            p.min_p = std::nextafter(p.min_p, 1.0);
            expect_ids(scores, {0});
        }
        p.min_p = 1;
        expect_ids(tied, {10, 13, 14, 15, 16, 17});

        // Non-contiguous survivors in two vectors plus a three-element tail.
        const float gaps[]{-9, 3, -9, 2, -9, 2, 3, 0, 3, -9, 3};
        p.min_p = 0.1;
        expect_ids(gaps, {1, 3, 5, 6, 8, 10});
        p.top_k = 200;
        expect_ids(gaps, {1, 3, 5, 6, 8, 10});
        const float sparse[]{test::masked, 4, test::masked, 1, test::masked, 4, test::masked};
        p = {};
        p.top_k = 5;
        expect_ids(sparse, {1, 5, 3});
    });
}
