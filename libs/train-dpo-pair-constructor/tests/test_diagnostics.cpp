#include <dpo/builder.hpp>

#include "check.hpp"

#include <array>
#include <string_view>

int main() {
    using namespace dpo;
    constexpr std::string_view names[]{"a", "b", "c", "d", "e", "f", "g", "h"};
    std::array<Candidate, 15> rows{};
    for (std::uint32_t i = 0; i < 7; ++i) {
        const double gap = i == 0 ? 0.01 : margin_edges[i - 1];
        rows[2 * i] = {names[i], "hi", "yes", gap, i + 1};
        rows[2 * i + 1] = {names[i], "lo", "no", 0, 7 - i};
    }
    rows.back() = {names[7], "only", "one", 42, 9};
    Builder b;
    Config config{.max_len_bias = 1, .validation_fraction = 0.3};
    const auto d = b.build(rows, config).diagnostics;
    CHECK(d.input_candidates == 15);
    CHECK(d.unique_candidates == 15);
    CHECK(d.input_prompts == 8);
    CHECK(d.covered_prompts == 7);
    CHECK(d.validation_prompts == 2);
    CHECK(d.train_pairs == 5);
    CHECK(d.validation_pairs == 2);
    CHECK(d.prompt_coverage() == 0.875);
    CHECK(near(d.length_correlation, -1));
    CHECK(near(d.mean_length_bias, 2 * (6.0 / 7 + 4.0 / 6 + 2.0 / 5) / 7));
    for (auto count : d.margin_histogram) {
        CHECK(count == 1);
    }

    for (std::uint32_t i = 0; i < 7; ++i) {
        rows[2 * i].length = 4'000'000'000U + i;
        rows[2 * i + 1].length = 4'000'000'000U + i * 2;
    }
    CHECK(near(b.build(rows, config).diagnostics.length_correlation, 1));
    for (std::uint32_t i = 0; i < 7; ++i) {
        rows[2 * i + 1].length = 4'000'000'000U + i * i;
    }
    const double expected = 84 / std::sqrt(7644.0);
    CHECK(near(b.build(rows, config).diagnostics.length_correlation, expected));
    for (auto& row : rows) {
        row.length = 0;
    }
    const auto constant = b.build(rows, config).diagnostics;
    CHECK(constant.length_correlation == 0);
    CHECK(constant.mean_length_bias == 0);
    const auto empty = b.build({}).diagnostics;
    CHECK(empty.length_correlation == 0);
    CHECK(empty.mean_length_bias == 0);
    CHECK(empty.prompt_coverage() == 0);
}
