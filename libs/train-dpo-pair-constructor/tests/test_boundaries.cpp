#include <dpo/builder.hpp>

#include "check.hpp"

#include <limits>

int main() {
    using namespace dpo;
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto max_score = std::numeric_limits<double>::max();
    constexpr auto max_len = std::numeric_limits<std::uint32_t>::max();
    static_assert(length_bias(0, 0) == 0);
    static_assert(length_bias(0, max_len) == 1);
    static_assert(length_bias(max_len, 0) == 1);
    static_assert(length_bias(max_len, max_len - 1) == 1.0 / max_len);

    Builder b;
    Candidate rows[]{{"p", "a", "x", -1, 100}, {"p", "b", "y", -2, 80}};
    for (auto mode : {Strategy::BestVsWorst, Strategy::BestVsHardNegative,
                      Strategy::AllValidMargins}) {
        Config c{.strategy = mode, .min_margin = 1, .max_len_bias = 0.2};
        CHECK(b.build(rows, c).pairs.size() == 1);
        c.max_len_bias = std::nextafter(0.2, 0.0);
        CHECK(b.build(rows, c).pairs.empty());
        c.max_len_bias = 1;
        c.min_margin = std::nextafter(1.0, 2.0);
        CHECK(b.build(rows, c).pairs.empty());
        c.min_margin = 0;
        c.max_pairs_per_prompt = 0;
        CHECK(b.build(rows, c).pairs.empty());
        c.max_pairs_per_prompt = 1;
        auto copy = rows[1];
        rows[1].score = rows[0].score;
        CHECK(b.build(rows, c).pairs.empty());
        rows[1] = copy;
    }
    for (double invalid : {-1.0, inf, -inf, nan}) {
        expect_error([&] { (void)b.build(rows, {.min_margin = invalid}); });
    }
    for (double invalid : {-1.0, inf, -inf, nan, 1.0001}) {
        expect_error([&] { (void)b.build(rows, {.max_len_bias = invalid}); });
        expect_error([&] { (void)b.build(rows, {.validation_fraction = invalid}); });
    }
    expect_error([&] { (void)b.build(rows, {.strategy = static_cast<Strategy>(99)}); });

    const auto valid = rows[1];
    const auto invalid_row = [&] {
        expect_error([&] { (void)b.build(rows); });
        rows[1] = valid;
    };
    for (double invalid : {inf, -inf, nan}) {
        rows[1].score = invalid;
        invalid_row();
    }
    rows[1].id = {};
    invalid_row();
    rows[1].prompt_hash = {};
    invalid_row();
    rows[1].id = "a";
    invalid_row();
    rows[1].prompt = "other";
    invalid_row();
    rows[1].stratum = "other";
    invalid_row();
    rows[1].verification = static_cast<Verification>(99);
    invalid_row();
    for (auto invalid : {"\xc0\x80", "\x80", "\xc3", "\xc3x", "\xe0\x80\x80",
                         "\xed\xa0\x80", "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "\xff"}) {
        rows[1].completion = invalid;
        invalid_row();
    }
    rows[0].score = max_score;
    rows[1].score = -max_score;
    expect_error<std::overflow_error>([&] { (void)b.build(rows); });
    rows[0].score = rows[1].score = 0;
    CHECK(b.build(rows).pairs.empty());
    rows[0].score = std::numeric_limits<double>::denorm_min();
    CHECK(b.build(rows).pairs.size() == 1);
}
