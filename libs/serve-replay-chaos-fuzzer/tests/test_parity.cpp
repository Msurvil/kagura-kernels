#include "chaos/replay.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>

int main() {
    struct Sample {
        std::uint64_t seed;
        std::uint64_t hash;
    };
    constexpr std::array<Sample, 4> golden{{
        {0, 10591873678009261132ULL},
        {1, 10066392208441573248ULL},
        {1ULL << 63, 6602609969004191537ULL},
        {UINT64_MAX, 14557242326198106534ULL}
    }};
    chaos::MockStreamingServer first(1024);
    chaos::MockStreamingServer second(2048);
    for (const auto [seed, hash] : golden) {
        const auto script = chaos::ChaosScenarioGenerator(seed).generate(1024);
        const auto report = first.replay(script);
        CHECK(report.ok() && report.trace_hash == hash);
        CHECK(second.replay(chaos::decode_script(chaos::encode_script(script))) == report);
        CHECK(std::ranges::equal(first.results(), second.results()));
    }
    // Exercise each individual seed bit and its complement.
    for (unsigned bit = 0; bit < 64; ++bit) {
        const std::uint64_t mask = std::uint64_t{1} << bit;
        for (const auto seed : {mask, ~mask}) {
            const auto script = chaos::ChaosScenarioGenerator(seed).generate(128);
            const auto regenerated = chaos::ChaosScenarioGenerator(seed).generate(128);
            CHECK(script.events == regenerated.events);
            const auto report = first.replay(script);
            CHECK(report.ok() && report == second.replay(regenerated));
            CHECK(std::ranges::equal(first.results(), second.results()));
        }
    }
}
