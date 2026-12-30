#include "support.hpp"

#include <string_view>

namespace test {

using Order = std::array<std::size_t, 17>;

void check_order(dpo::Curriculum mode, const Order& expected) {
    std::array<dpo::PreferencePair, 17> rows{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = test::row(i, static_cast<double>(i % 5));
    }
    dpo::CurriculumScheduler scheduler(rows.size(), {mode, 3, 4, 12345});
    for (int pass = 0; pass < 2; ++pass) {
        scheduler.prepare(rows);
        Order actual{};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto e = pass == 0 ? i : 2 - i;
            auto buffer = std::span(actual).subspan(e * 6);
            const auto slice = scheduler.epoch(e, buffer);
            CHECK(slice.indices().data() == buffer.data());
        }
        CHECK(actual == expected);
    }
    dpo::CurriculumScheduler changed(rows.size(), {mode, 3, 4, 12346});
    changed.prepare(rows);
    Order other{};
    for (std::size_t e = 0; e < 3; ++e) {
        (void)changed.epoch(e, std::span(other).subspan(e * 6));
    }
    CHECK(other != expected);
}

} // namespace test

int main() {
    test::check_order(dpo::Curriculum::EasyToHard,
                      {9, 3, 14, 4, 13, 8, 11, 7, 12, 2, 16, 6, 1, 5, 0, 10, 15});
    test::check_order(dpo::Curriculum::HardMining,
                      {5, 0, 10, 15, 11, 6, 7, 1, 16, 2, 12, 3, 13, 4, 14, 8, 9});
    test::check_order(dpo::Curriculum::BandedInterleaved,
                      {3, 8, 0, 2, 10, 6, 4, 9, 7, 15, 1, 16, 13, 14, 5, 11, 12});

    const dpo::PromptSplitter splitter({12345, 1500, 2500});
    constexpr std::string_view expected = "RRTTTTRRTRVRRTRVTTVVTTTRRRRRRRRV";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto split = splitter.assign(i);
        CHECK(expected[i] == (split == dpo::Split::Train ? 'R' : split == dpo::Split::Test ? 'T' : 'V'));
    }
    std::array<dpo::PreferencePair, 15> input{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = test::row(i, 1, i < 12 ? 12 : 10, i < 12 ? 10 : 12);
    }
    dpo::LengthDebiasFilter filter(input.size(), {12345});
    CHECK(filter.apply(input, input) == 6);
    constexpr std::array<std::uint64_t, 6> ids{4, 7, 8, 12, 13, 14};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        CHECK(input[i].prompt_id == ids[i]);
    }
}
