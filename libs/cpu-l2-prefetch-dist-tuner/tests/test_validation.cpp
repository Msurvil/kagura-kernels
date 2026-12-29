#include "check.hpp"
#include "l2prefetch/tuner.hpp"

#include <limits>

namespace lp = l2prefetch;

int main() {
    lp::StridePrefetchTuner tuner;
    for (const auto stride : std::array<std::size_t, 5>{0, 1, 18, 64, std::numeric_limits<std::size_t>::max()}) {
        CHECK(tests::invalid_argument([&] { lp::stream({}, stride); }));
        CHECK(tests::invalid_argument([&] { lp::line_pattern(stride); }));
        CHECK(tests::invalid_argument([&] { tuner.run({}, stride); }));
        CHECK(tests::invalid_argument([&] { tuner.plan(stride); }));
        CHECK(tests::invalid_argument([&] { tuner.complete(stride, 1); }));
        CHECK(tests::invalid_argument([&] { tuner.best(stride); }));
        CHECK(tests::invalid_argument([&] { tuner.ready(stride); }));
    }
    std::array<std::byte, 145> bytes{};
    for (auto stride : lp::block_strides) {
        tests::every_setting([&](lp::Setting setting) {
            CHECK(lp::stream({}, stride, setting) == 0);
        });
        for (auto length : {stride - 1, stride + 1}) {
            auto partial = std::span(bytes).first(length);
            CHECK(tests::invalid_argument([&] { lp::stream(partial, stride); }));
            CHECK(tests::invalid_argument([&] { tuner.run(partial, stride); }));
        }
        for (auto bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
            CHECK(tests::invalid_argument([&] { tuner.complete(stride, bad); }));
        }
        CHECK(tuner.plan(stride).setting == lp::Setting{});
        CHECK(tuner.plan(stride).measure);
    }
    CHECK(tests::invalid_argument([] { lp::stream({}, 17, {lp::Hint::t0, 3}); }));
    CHECK(tests::invalid_argument([] { lp::stream({}, 17, {lp::Hint::none, 33}); }));
    CHECK(tests::invalid_argument([] { lp::stream({}, 17, {static_cast<lp::Hint>(99), 2}); }));
}
