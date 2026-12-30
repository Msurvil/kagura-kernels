#include "check.hpp"

#include <stdexcept>

using namespace serve_sampler;

int main() {
    bool rejected = false;
    try {
        SamplerPipeline zero(0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
    SamplerPipeline automatic(16);
    CHECK(automatic.capacity() == 16);
    CHECK(automatic.backend() == (serve_sampler::avx2_available() ? Backend::avx2 : Backend::scalar));
    if (!serve_sampler::avx2_available()) {
        rejected = false;
        try {
            SamplerPipeline unsupported(1, Backend::avx2);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }

    test::each_mode([](Backend backend, Math math) {
        SamplerPipeline pipeline(17, backend, math);
        CHECK(pipeline.distribution().empty());
        const float scores[]{1, 2, 3, 4};
        CHECK(pipeline.sample(scores, {}, 7).status == Status::ok);
        auto error = [&](Sample s, Status expected) {
            CHECK(s.status == expected);
            CHECK(s.token == no_token);
            CHECK(pipeline.distribution().empty());
        };
        error(pipeline.sample({}, {}, 7), Status::invalid_size);
        std::vector<float> values(18, test::masked);
        error(pipeline.sample(values, {}, 7), Status::invalid_size);
        values.pop_back();
        const TokenId history[]{0, 4};
        error(pipeline.sample(scores, {}, 0, history), Status::invalid_history);
        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        for (float t : {0.0f, 0.3f}) {
            Parameters p;
            p.temperature = t;
            p.top_k = 3;
            error(pipeline.sample(values, p, 7), Status::all_masked);
            values[1] = 0;
            CHECK(pipeline.sample(values, p, 7).token == 1);
            for (auto i : {0, 7, 8, 15, 16}) {
                for (float invalid : {nan, inf}) {
                    values[i] = invalid;
                    error(pipeline.sample(values, p, 7), Status::invalid_logit);
                }
                values[i] = test::masked;
            }
            values[1] = test::masked;
        }
        for (float bad : {-1.0f, inf, nan}) {
            Parameters p;
            p.temperature = bad;
            error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
            p = {};
            p.repetition_penalty = bad;
            error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
        }
        for (double bad : {-0.01, 1.01, static_cast<double>(nan)}) {
            Parameters p;
            p.min_p = bad;
            error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
            p = {};
            p.top_p = bad;
            error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
        }
        Parameters p;
        p.frequency_penalty = inf;
        error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
        p = {};
        p.presence_penalty = nan;
        error(pipeline.sample(scores, p, 7), Status::invalid_parameters);
        p = {};
        p.top_k = std::numeric_limits<std::size_t>::max();
        const auto s = pipeline.sample(scores, p, 7);
        test::simplex(pipeline.distribution(), s, 4);
    });
}
