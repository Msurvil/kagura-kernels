#include <dpo/builder.hpp>

#include "check.hpp"

int main() {
    using namespace dpo;
    Candidate rows[]{
        {"b", "same", "no", 1, 10},
        {"a", "top", "best", 10, 100, Verification::Passed},
        {"a", "far", "too long", 0, 300},
        {"a", "low", "bad", 1, 100, Verification::Failed},
        {"a", "close", "close", 9.5, 100, Verification::Failed},
        {"a", "near", "almost", 9, 100, Verification::Passed},
        {"a", "hard", "tricky", 8, 80, Verification::Failed},
        {"a", "same", "best", 9, 100},
        {"a", "top", "best", 10, 100, Verification::Passed},
        {"b", "top", "yes", 2, 10},
        {"c", "only", "one", 1, 10},
    };
    Builder builder;
    Config config{.min_margin = 1, .max_len_bias = 0.2};
    auto data = builder.build(rows, config);
    CHECK(data.pairs.size() == 2);
    CHECK(data.diagnostics.unique_candidates == 9);
    CHECK(data.pairs[0].chosen->id == "top");
    CHECK(data.pairs[0].rejected->id == "low");
    CHECK(data.pairs[1].chosen->prompt_hash == "b");
    CHECK(data.pairs[1].rejected->id == "same");
    CHECK(data.pairs[0].weight == 1);

    config.strategy = Strategy::BestVsHardNegative;
    data = builder.build(rows, config);
    CHECK(data.pairs.size() == 2);
    CHECK(data.pairs[0].rejected->id == "hard");
    CHECK(data.pairs[1].margin() == 1);
    rows[3].verification = rows[6].verification = Verification::Unknown;
    CHECK(builder.build(rows, config).pairs[0].rejected->id == "near");

    Candidate ties[]{
        {"p", "d", "loss", 0, 1}, {"p", "b", "b", 2, 1},
        {"p", "a", "a", 2, 1}, {"p", "c", "other", 0, 1},
        {"p", "e", "failed", 4, 1, Verification::Failed},
    };
    for (auto strategy : {Strategy::BestVsWorst, Strategy::BestVsHardNegative}) {
        data = builder.build(ties, {.strategy = strategy});
        CHECK(data.pairs.size() == 1);
        CHECK(data.pairs[0].chosen->id == "a");
        CHECK(data.pairs[0].rejected->id == "c");
    }
    data = builder.build(ties, {.strategy = Strategy::AllValidMargins});
    CHECK(data.pairs.size() == 4);
    for (const auto& pair : data.pairs) {
        CHECK(pair.chosen->verification != Verification::Failed);
        CHECK(pair.chosen->score > pair.rejected->score);
        CHECK(pair.chosen->id != pair.rejected->id);
    }
}
