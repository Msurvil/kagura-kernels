#include <dpo/builder.hpp>

#include "check.hpp"

#include <array>
#include <limits>

int main() {
    using namespace dpo;
    Candidate rows[]{
        {"p", "a", "X", 3, 100}, {"p", "b", "Y", 2, 100},
        {"p", "c", "Z", 0, 100}, {"p", "d", "W", -1, 300},
    };
    Builder builder;
    Config config{.strategy = Strategy::AllValidMargins, .max_pairs_per_prompt = 3};
    auto data = builder.build(rows, config);
    CHECK(data.pairs.size() == 3);
    double total = 0;
    for (const auto& p : data.pairs) {
        CHECK(near(p.weight, p.margin() / 6));
        total += p.weight;
    }
    CHECK(near(total, 1.0));

    config.max_pairs_per_prompt = 2;
    std::array<int, 4> counts{};
    double estimate = 0;
    constexpr int repetitions = 4096;
    for (std::uint64_t seed = 0; seed < repetitions; ++seed) {
        config.seed = seed;
        data = builder.build(rows, config);
        CHECK(data.pairs.size() == 2);
        CHECK(data.pairs[0].margin() != data.pairs[1].margin());
        for (const auto& p : data.pairs) {
            CHECK(near(p.weight, p.margin() / 4));
            ++counts[static_cast<std::size_t>(p.margin())];
            estimate += p.weight * p.margin();
        }
    }
    for (std::size_t i = 1; i < counts.size(); ++i) {
        CHECK(near(static_cast<double>(counts[i]) / repetitions, 2.0 / 3, 0.03));
    }
    CHECK(near(estimate / repetitions, 14.0 / 6, 0.05));

    config.max_pairs_per_prompt = std::numeric_limits<std::size_t>::max();
    rows[0].score = std::numeric_limits<double>::max();
    data = builder.build(rows, config);
    CHECK(data.pairs.size() == 3);
    total = 0;
    for (const auto& p : data.pairs) {
        CHECK(p.weight > 0);
        total += p.weight;
    }
    CHECK(near(total, 1.0));
}
