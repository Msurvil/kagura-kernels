#include <dpo/builder.hpp>

#include "check.hpp"

#include <array>
#include <map>
#include <string>

int main() {
    using namespace dpo;
    std::array<std::string, 20> hashes;
    std::array<Candidate, 60> rows{};
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        hashes[i] = "prompt-" + std::to_string(i);
        const auto label = i < 5 ? "math" : i < 12 ? "code" : "writing";
        rows[3 * i] = {hashes[i], "a", "X", 1, 2, Verification::Passed, "", label};
        rows[3 * i + 1] = {hashes[i], "b", "Y", 0.5, 2, Verification::Passed, "", label};
        rows[3 * i + 2] = {hashes[i], "c", "Z", 0, 2, Verification::Failed, "", label};
    }
    Builder b;
    Config config{.strategy = Strategy::AllValidMargins, .validation_fraction = 0.25};
    const auto check_split = [&]() {
        const auto data = b.build(rows, config);
        CHECK(data.diagnostics.validation_prompts == 5);
        CHECK(data.diagnostics.train_pairs == 45);
        CHECK(data.diagnostics.validation_pairs == 15);
        std::map<std::string_view, Split> prompts;
        std::map<std::string_view, int> validation;
        for (const auto& pair : data.pairs) {
            const auto [it, inserted] = prompts.emplace(pair.chosen->prompt_hash, pair.split);
            CHECK(pair.chosen->prompt_hash == pair.rejected->prompt_hash);
            CHECK(it->second == pair.split);
            if (inserted && pair.split == Split::Validation) {
                ++validation[pair.chosen->stratum];
            }
        }
        CHECK(prompts.size() == 20);
        CHECK(validation["math"] == 1);
        CHECK(validation["code"] == 2);
        CHECK(validation["writing"] == 2);
        return prompts;
    };
    const auto original = check_split();
    CHECK(check_split() == original);
    ++config.seed;
    CHECK(check_split() != original);

    // Without explicit labels the largest eligible margin defines the stratum.
    for (auto& row : rows) {
        if (row.stratum == "writing") {
            row.score *= 10;
        }
        row.stratum = {};
    }
    config.max_pairs_per_prompt = 1;
    const auto data = b.build(rows, config);
    int high = 0, low = 0;
    for (const auto& p : data.pairs) {
        if (p.split == Split::Validation) {
            (p.margin() >= 5 ? high : low)++;
        }
    }
    CHECK(high == 2 && low == 3);

    config.validation_fraction = 0;
    CHECK(b.build(rows, config).diagnostics.train_pairs == 20);
    config.validation_fraction = 1;
    CHECK(b.build(rows, config).diagnostics.validation_pairs == 20);
    config.validation_fraction = 0.125;
    CHECK(b.build(rows, config).diagnostics.validation_prompts == 3);
}
