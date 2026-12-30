#include "support.hpp"

int main() {
    constexpr std::size_t prompts = 4096;
    std::vector<dpo::PreferencePair> input;
    for (int pass = 0; pass < 4; ++pass) {
        for (std::size_t i = 0; i < prompts; ++i) {
            auto pair = test::row(i, pass + 2, 50, 60, pass < 2 ? -1 : 1);
            if (pass % 2 == 0) {
                std::swap(pair.chosen_len, pair.rejected_len);
            }
            input.push_back(pair);
        }
    }
    const dpo::PromptSplitter splitter({928, 1500, 500});
    dpo::LengthDebiasFilter length(input.size());
    dpo::MarginFilter margin;
    dpo::CurriculumScheduler schedule(input.size(), {dpo::Curriculum::BandedInterleaved, 7, 29, 7});
    std::vector<std::size_t> indices(input.size());
    std::vector<dpo::PreferencePair> selected(input.size());
    std::array<std::size_t, prompts> visits{};
    std::array<dpo::Split, prompts> owner{};
    std::size_t total = 0;
    for (const auto split : {dpo::Split::Train, dpo::Split::Validation, dpo::Split::Test}) {
        const auto n = splitter.select(split, input, selected);
        CHECK(n > 0 && n % 4 == 0);
        auto data = std::span(selected).first(n);
        CHECK(margin.apply(data, data).kept == n);
        CHECK(length.apply(data, data) == n);
        schedule.prepare(data);
        for (std::size_t e = 0; e < 7; ++e) {
            const auto slice = schedule.epoch(e, indices);
            for (auto i : slice.indices()) {
                const auto id = data[i].prompt_id;
                CHECK(splitter.assign(id) == split);
                CHECK(visits[id] == 0 || owner[id] == split);
                owner[id] = split;
                ++visits[id];
                ++total;
            }
        }
    }
    CHECK(total == input.size());
    for (auto n : visits) {
        CHECK(n == 4);
    }
    std::reverse(input.begin(), input.end());
    const dpo::PromptSplitter replay({928, 1500, 500});
    for (const auto& row : input) {
        CHECK(owner[row.prompt_id] == replay.assign(row.prompt_id));
    }
    const dpo::PromptSplitter all_test({0, 0, 10000});
    CHECK(all_test.select(dpo::Split::Test, input, input) == input.size());
    CHECK(all_test.select(dpo::Split::Train, input, input) == 0);
}
