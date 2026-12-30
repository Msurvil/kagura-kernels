#include "check.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <random>
#include <vector>

namespace test {

std::size_t blocks(std::string_view text) {
    return (text.size() + 2) / 3;
}

void check_costs(const cn::Prompt& prompt, cn::TokenCounter count) {
    test::verify_offsets(prompt);
    for (std::size_t i = 0; i < prompt.messages().size(); ++i) {
        const auto& entry = prompt.messages()[i];
        const auto bytes = test::fragment(prompt, i);
        if (entry.message.role == Role::ImagePlaceholder) {
            constexpr std::string_view marker = "<image id=\"frame\"/>";
            const auto pos = bytes.find(marker);
            CHECK(pos != std::string_view::npos);
            CHECK(entry.tokens == count(bytes.substr(0, pos)) + entry.message.image_tokens +
                                  count(bytes.substr(pos + marker.size())));
        } else {
            CHECK(entry.tokens == count(bytes));
        }
    }
}

// Store the expected boundaries as we generate the history, independently of the renderer.
struct Scenario {
    std::deque<std::string> ids;
    std::vector<Message> source;
    std::vector<std::size_t> starts;
    bool system;

    explicit Scenario(std::mt19937& rng) : system(rng() % 2 != 0) {
        const auto rounds = 2U + rng() % 9;
        if (system) {
            source.push_back({Role::System, "rules"});
        }
        for (std::size_t round = 0; round < rounds; ++round) {
            starts.push_back(source.size());
            const bool image_first = rng() % 3 == 0;
            if (image_first) {
                source.push_back(Message::image("frame", rng() % 800));
            }
            if (!image_first || rng() % 2 != 0) {
                source.push_back({Role::User, rng() % 2 == 0 ? "query" : "look <here>\nthen decide"});
            }
            if (round == 0 || rng() % 2 == 0) {
                source.push_back(Message::image("frame", rng() % 500));
                if (rng() % 2 != 0) {
                    source.push_back({Role::User, "details"});
                }
            }
            if (round + 1 == rounds && rng() % 3 == 0) {
                break;
            }
            const auto batches = round == 0 ? 1U : rng() % 3;
            for (std::size_t batch = 0; batch < batches; ++batch) {
                if (rng() % 2 == 0) {
                    source.push_back({Role::Assistant, "checking"});
                }
                const auto calls = 1U + rng() % 3;
                const auto first = ids.size();
                for (std::size_t i = 0; i < calls; ++i) {
                    ids.push_back(std::to_string(ids.size()));
                    source.push_back(Message::call(ids.back(), "search"));
                }
                const bool reverse = rng() % 2 != 0;
                for (std::size_t i = 0; i < calls; ++i) {
                    const auto id = reverse ? first + calls - i - 1 : first + i;
                    source.push_back(Message::result(ids[id], "result"));
                }
            }
            if (batches == 0 || rng() % 2 == 0) {
                source.push_back({Role::Assistant, "response"});
            }
        }
        starts.push_back(source.size());
    }
};

void check_cut(const Scenario& scenario, const cn::Prompt& full, const cn::Prompt& cut,
               const std::vector<std::size_t>& costs, cn::Budget budget, cn::TokenCounter count) {
    CHECK(cut.total_tokens() <= budget.max_prompt_tokens);
    const std::size_t base = scenario.system ? 1 : 0;
    if (costs.back() > budget.max_prompt_tokens) {
        test::expect_error(cut, cn::Error::SystemTooLarge);
        return;
    }
    CHECK(cut.status());
    test::check_costs(cut, count);
    std::size_t greedy = costs.size() - 1;
    while (greedy > 0 && costs[greedy - 1] <= budget.max_prompt_tokens) {
        --greedy;
    }
    const auto omitted = cut.omitted_exchanges();
    CHECK(omitted >= greedy && omitted < costs.size());
    if (greedy < costs.size() - 1) {
        CHECK(omitted < costs.size() - 1);
    }
    if (scenario.system) {
        CHECK(!cut.messages().empty());
        CHECK(test::fragment(cut, 0) == test::fragment(full, 0));
    }
    if (cut.summarized()) {
        CHECK(budget.strategy == cn::Strategy::SlidingSummaryWindow && greedy != 0);
        CHECK(cut.messages().size() >= base + 2);
        CHECK(cut.messages()[base].message.role == Role::User);
        CHECK(cut.messages()[base + 1].message.role == Role::Assistant);
        const auto extra = cut.messages()[base].tokens + cut.messages()[base + 1].tokens;
        CHECK(extra <= budget.max_summary_tokens);
        CHECK(cut.total_tokens() == costs[omitted] + extra);
    } else {
        CHECK(omitted == greedy);
        CHECK(cut.total_tokens() == costs[greedy]);
    }

    // Exact suffix equality proves no call, result, assistant preamble or image was split.
    const auto first = scenario.starts[omitted];
    const auto prefix = base + (cut.summarized() ? 2 : 0);
    CHECK(cut.messages().size() == prefix + scenario.source.size() - first);
    for (std::size_t i = first; i < scenario.source.size(); ++i) {
        const auto j = prefix + i - first;
        CHECK(test::same(cut.messages()[j].message, scenario.source[i]));
        CHECK(test::fragment(cut, j) == test::fragment(full, i));
        CHECK(cut.messages()[j].tokens == full.messages()[i].tokens);
    }
}

} // namespace test

int main() {
    std::mt19937 rng(0x59b1c47U);
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    std::size_t cases = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const test::Scenario scenario(rng);
        auto raw = scenario.source;
        if (scenario.system) {
            std::rotate(raw.begin(), raw.begin() + 1, raw.end());
        }
        const cn::ChatTemplate style{trial % 2 == 0 ? cn::Format::ChatML : cn::Format::RoleTags,
                                     trial % 4 < 2 ? cn::count_bytes : test::blocks};
        const auto full = renderer.render(normalizer.normalize(raw), style);
        CHECK(full.status());
        CHECK(full.messages().size() == scenario.source.size());
        test::check_costs(full, style.count);
        std::vector<std::size_t> costs(scenario.starts.size());
        costs.back() = scenario.system ? full.messages().front().tokens : 0;
        for (std::size_t k = costs.size() - 1; k > 0; --k) {
            costs[k - 1] = costs[k];
            for (auto i = scenario.starts[k - 1]; i < scenario.starts[k]; ++i) {
                const auto& entry = full.messages()[i];
                CHECK(entry.starts_exchange == (i == scenario.starts[k - 1]));
                CHECK(test::same(entry.message, scenario.source[i]));
                costs[k - 1] += entry.tokens;
            }
        }
        CHECK(full.total_tokens() == costs.front());
        const auto boundary = costs[rng() % (costs.size() - 1)];
        const std::array<std::size_t, 10> limits{0, costs.back(), costs.front(), costs.front() + 1,
            costs.front() - 1, boundary - 1, boundary, boundary + 1,
            rng() % costs.front(), rng() % costs.front()};
        for (const auto limit : limits) {
            for (auto strategy : {cn::Strategy::KeepSystemAndRecent, cn::Strategy::SlidingSummaryWindow}) {
                const cn::Budget budget{limit, strategy, rng() % 256};
                const auto cut = truncator.truncate(full, budget);
                test::check_cut(scenario, full, cut, costs, budget, style.count);
                ++cases;
            }
        }
    }
    std::printf("3000 histories, %zu budget and suffix checks\n", cases);
}
