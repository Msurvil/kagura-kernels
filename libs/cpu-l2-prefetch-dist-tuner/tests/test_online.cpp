#include "check.hpp"
#include "l2prefetch/tuner.hpp"

#include <algorithm>
#include <vector>

namespace lp = l2prefetch;
using Tuner = lp::StridePrefetchTuner;

int main() {
    Tuner tuner;
    std::vector<std::byte> bytes(144 * 129);
    tests::fill(bytes);
    for (auto stride : lp::block_strides) {
        CHECK(tuner.run({}, stride) == 0);
        CHECK(tuner.plan(stride).setting == lp::Setting{});
        const auto data = std::span(bytes).first(stride * 129);
        const auto expected = tests::reference(data);
        for (std::size_t i = 0; i < Tuner::warmup_calls; ++i) {
            CHECK(!tuner.ready(stride));
            CHECK(tuner.plan(stride).measure);
            CHECK(tuner.run(data, stride) == expected);
        }
        CHECK(tuner.ready(stride));
        const auto winner = tuner.best(stride);
        CHECK(std::find(lp::candidates.begin(), lp::candidates.end(), winner) != lp::candidates.end());
        CHECK(tests::invalid_argument([&] { tuner.run(data.subspan(1), stride); }));
        for (std::size_t i = 1; i < Tuner::probe_period; ++i) {
            CHECK(!tuner.plan(stride).measure);
            CHECK(tuner.plan(stride).setting == winner);
            CHECK(tuner.run(data, stride) == expected);
        }
        CHECK(tuner.plan(stride).measure);
        CHECK(tuner.run(data, stride) == expected);
        CHECK(!tuner.plan(stride).measure);
    }
}
