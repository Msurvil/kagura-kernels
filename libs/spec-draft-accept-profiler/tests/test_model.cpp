#include "spec_draft/model.hpp"
#include "spec_draft/profiler.hpp"
#include "check.hpp"

#include <array>
#include <limits>

using namespace spec_draft;

int main() {
    const Model model{0.5, 0.125, 1.0};
    const auto tie = model.evaluate(2, 1.5);
    CHECK(tie && tie->expected_committed == 1.75);
    CHECK(tie->speedup == 1.0 && !tie->beats_baseline);
    CHECK(model.evaluate(2, std::nextafter(1.5, 0.0))->beats_baseline);
    CHECK(!model.evaluate(2, std::nextafter(1.5, 2.0))->beats_baseline);

    const std::array costs{1.1, 1.0, 1.8, 1.1};
    const auto best = model.optimal(costs);
    CHECK(best && best->depth == 2 && best->beats_baseline);
    CHECK(best->round_ms == 1.25 && near(best->speedup, 1.4));
    CHECK(near(best->ms_per_token, 1.25 / 1.75));
    CHECK(Model{0, 0.1, 1}.optimal(costs)->depth == 0);
    CHECK(Model{1, 0, 1}.optimal(std::array{1.0, 1.5, 2.0})->depth == 1);
    CHECK(Model{1, 0, 1}.optimal(std::array{2.0, 3.0, 4.0})->depth == 0);

    // Reference sum uses individual powers, including values close to 1.
    std::array<double, max_depth> curve{};
    for (const double alpha : {0.0, 0.1, 0.7, 0.999, std::nextafter(1.0, 0.0), 1.0}) {
        const Model trial{alpha, 0.025, 2};
        double fastest = 1.0;
        std::size_t expected_depth = 0;
        long double mean = 1.0L;
        for (std::size_t k = 1; k <= max_depth; ++k) {
            mean += std::pow(static_cast<long double>(alpha), static_cast<int>(k));
            const double cost = 1.3 + static_cast<double>(k * k) * 0.001;
            curve[k - 1] = cost;
            const auto result = trial.evaluate(k, cost);
            CHECK(result && near(result->expected_committed, static_cast<double>(mean)));
            const double ratio = 2 * static_cast<double>(mean) / (0.025 * static_cast<double>(k) + cost);
            CHECK(near(result->speedup, ratio));
            if (ratio > fastest) {
                fastest = ratio;
                expected_depth = k;
            }
        }
        CHECK(trial.optimal(curve)->depth == expected_depth);
        CHECK(near(trial.optimal(curve)->speedup, fastest));
    }

    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<double>::infinity();
    CHECK(!model.evaluate(0, 1) && !model.evaluate(max_depth + 1, 1));
    CHECK(!model.evaluate(1, 0) && !model.evaluate(2, nan));
    CHECK(!model.optimal({}));
    CHECK(!model.optimal(std::array<double, max_depth + 1>{}));
    CHECK(!model.optimal(std::array{1.0, 0.0}) && !model.optimal(std::array{1.0, inf}));
    CHECK(!Model{nan, 0, 1}.optimal(costs) && !Model{1.01, 0, 1}.optimal(costs));
    CHECK(!Model{-0.1, 0, 1}.evaluate(1, 1) && !Model{0, -1, 1}.evaluate(1, 1));
    CHECK(!Model{0, inf, 1}.evaluate(1, 1) && !Model{0, 0, 0}.evaluate(1, 1));
    CHECK(!Model{1, std::numeric_limits<double>::max(), 1}.evaluate(2, 1));
}
