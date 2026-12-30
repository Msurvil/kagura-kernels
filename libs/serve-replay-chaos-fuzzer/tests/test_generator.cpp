#include "chaos/scenario.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>

int main() {
    const chaos::ChaosScenarioGenerator generator(0);
    const std::array<chaos::Event, 4> golden{{
        {1, 0, 32, chaos::Kind::stream, 1, 4, 1},
        {2, 1, 32, chaos::Kind::bad_sse, 1, 12, 2},
        {3, 1, 32, chaos::Kind::timeout, 13, 12, 1},
        {4, 2, 32, chaos::Kind::bad_json, 1, 2, 1}
    }};
    std::array<chaos::Event, 4> filled{};
    generator.fill(filled);
    CHECK(filled == golden);
    constexpr std::size_t count = 50'000;
    const auto mixed = generator.generate(count);
    CHECK(std::equal(golden.begin(), golden.end(), mixed.events.begin()));
    CHECK(mixed == generator.generate(count));
    CHECK(mixed.events != chaos::ChaosScenarioGenerator(1).generate(count).events);
    chaos::validate(mixed.events);

    const auto simultaneous = chaos::ChaosScenarioGenerator(0, chaos::Arrivals::simultaneous).generate(count);
    std::size_t huge = 0;
    std::array<unsigned, static_cast<std::size_t>(chaos::Kind::count)> kinds{};
    unsigned burst = 0;
    unsigned peak = 0;
    chaos::Tick previous = 0;
    for (std::size_t i = 0; i < count; ++i) {
        auto event = mixed.events[i];
        CHECK(event.id == i + 1);
        huge += event.tokens == chaos::huge_tokens;
        ++kinds[static_cast<std::size_t>(event.kind)];
        burst = previous == event.at ? burst + 1 : 1;
        peak = std::max(peak, burst);
        previous = event.at;
        event.at = 0;
        CHECK(event == simultaneous.events[i]);
    }
    CHECK(huge > 5800 && huge < 6700);
    CHECK(peak >= 60 && peak <= 63);
    for (const auto total : kinds) {
        CHECK(total >= 3000);
    }

    // Count empty ticks too, and exclude the final, possibly truncated tick.
    const auto poisson = chaos::ChaosScenarioGenerator(42, chaos::Arrivals::poisson).generate(count);
    std::vector<std::uint32_t> bins(poisson.events.back().at);
    for (const auto& e : poisson.events) {
        if (e.at < bins.size()) {
            ++bins[e.at];
        }
    }
    CHECK(bins.size() > 12'000 && bins.size() < 13'000);
    std::uint64_t deviation = 0;
    for (auto n : bins) {
        const auto difference = static_cast<int>(n) - 4;
        deviation += static_cast<unsigned>(difference * difference);
    }
    CHECK(deviation * 10 > bins.size() * 37 && deviation * 10 < bins.size() * 43);
}
