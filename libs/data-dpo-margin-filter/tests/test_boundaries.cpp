#include "support.hpp"

int main() {
    using Invalid = std::invalid_argument;
    using Capacity = std::length_error;
    using Range = std::out_of_range;
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan_value = std::numeric_limits<double>::quiet_NaN();
    constexpr auto max = std::numeric_limits<double>::max();
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto row = test::row(1);
    for (const auto beta : {-1.0, 0.0, nan_value, inf}) {
        CHECK(test::throws<Invalid>([&] { (void)dpo::reward(row, {beta}); }));
    }
    for (const auto threshold : {-1.0, nan_value, inf}) {
        CHECK(test::throws<Invalid>([&] { dpo::MarginFilter f({threshold, 1}); }));
        CHECK(test::throws<Invalid>([&] { dpo::MarginFilter f({1, threshold}); }));
    }
    CHECK(test::throws<Invalid>([&] { (void)dpo::reward(row, {1, inf}); }));
    CHECK(test::throws<std::overflow_error>([&] { (void)dpo::reward(row, {1, max}); }));
    CHECK(test::throws<std::overflow_error>([&] { (void)dpo::reward(test::row(1, max), {2}); }));
    CHECK(test::throws<Invalid>([] { dpo::PromptSplitter s({1, 5001, 5000}); }));
    CHECK(test::throws<Invalid>([] { dpo::PromptSplitter s({1, 0xffffffffU, 1}); }));
    CHECK(test::throws<Invalid>([] { dpo::CurriculumScheduler s(1, {.epochs = 0}); }));
    CHECK(test::throws<Invalid>([] { dpo::CurriculumScheduler s(1, {.batch_size = 0}); }));
    CHECK(test::throws<Invalid>([] { dpo::CurriculumScheduler s(1, {static_cast<dpo::Curriculum>(4)}); }));

    std::array rows{row, row, row};
    auto first = std::span(rows).first(2);
    auto one = first.first(1);
    dpo::LengthDebiasFilter length(2);
    const dpo::MarginFilter margin;
    const dpo::PromptSplitter split;
    dpo::CurriculumScheduler scheduler(2);
    CHECK(test::throws<Capacity>([&] { (void)length.apply(rows, rows); }));
    CHECK(test::throws<Capacity>([&] { (void)length.apply(first, one); }));
    CHECK(test::throws<Capacity>([&] { (void)margin.apply(first, one); }));
    CHECK(test::throws<Capacity>([&] { (void)split.select(dpo::Split::Train, first, one); }));
    CHECK(test::throws<Invalid>([&] { (void)split.select(static_cast<dpo::Split>(3), rows, rows); }));
    CHECK(test::throws<Invalid>([&] { (void)margin.apply(first, std::span(rows).last(2)); }));
    CHECK(test::throws<Capacity>([&] { scheduler.prepare(rows); }));
    scheduler.prepare(first);
    std::array<std::size_t, 2> buffer{};
    CHECK(test::throws<Capacity>([&] { (void)scheduler.epoch(0, std::span(buffer).first(1)); }));
    CHECK(test::throws<Range>([&] { (void)scheduler.epoch_size(1); }));
    CHECK(test::throws<Range>([&] { (void)scheduler.epoch(0, buffer).batch(1); }));
    CHECK(test::throws<Range>([&] { scheduler.refresh(1, first); }));
    CHECK(test::throws<Invalid>([&] { scheduler.refresh(0, one); }));
    first[1].chosen_score = inf;
    CHECK(test::throws<Invalid>([&] { scheduler.refresh(0, first); }));
    CHECK(scheduler.epoch_size(0) == 2);

    using Pair = dpo::PreferencePair;
    for (const auto field : {&Pair::chosen_score, &Pair::rejected_score,
                             &Pair::logp_chosen, &Pair::logp_rejected,
                             &Pair::ref_logp_chosen, &Pair::ref_logp_rejected}) {
        for (double value : {inf, -inf, nan_value}) {
            first[1] = row;
            first[1].*field = value;
            CHECK(test::throws<Invalid>([&] { (void)margin.classify(first[1]); }));
            CHECK(test::throws<Invalid>([&] { (void)length.apply(first, first); }));
            CHECK(test::throws<Invalid>([&] { (void)dpo::bias_stats(first); }));
            CHECK(test::throws<Invalid>([&] { scheduler.prepare(first); }));
            CHECK(scheduler.epoch_size(0) == 0);
        }
    }
    first[1] = row;
    dpo::CurriculumScheduler huge(2, {dpo::Curriculum::HardMining, limit, limit});
    huge.prepare(first);
    CHECK(huge.epoch(limit - 1, {}).batch_count() == 0);
    CHECK(huge.epoch(0, buffer).batch(0).size() == 1);
    CHECK(test::throws<Range>([&] { (void)huge.epoch(2, {}).batch(0); }));
    dpo::LengthDebiasFilter empty(0);
    CHECK(empty.apply({}, {}) == 0);
    constexpr auto longest = std::numeric_limits<std::uint32_t>::max();
    std::array extremes{test::row(0, 1, 1, longest), test::row(1, 1, longest, 1),
                        test::row(2, 1, 0, longest), test::row(3, 1, longest, 0)};
    dpo::LengthDebiasFilter exact(4);
    CHECK(exact.apply(extremes, extremes) == 4);
}
