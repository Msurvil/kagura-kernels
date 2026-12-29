#include <dvr/ledger.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr std::size_t steps = 8;
constexpr std::size_t warmup = 10'000;
constexpr std::size_t rounds = 200'000;
constexpr std::size_t samples = 7;
constexpr std::size_t page_size = 16;
constexpr std::size_t window = 32;
constexpr std::size_t experts = 64;
constexpr std::size_t capacity = (window + (rounds + warmup) * steps) / page_size;
constexpr auto routes = [] {
    std::array<std::array<dvr::ExpertId, 2>, experts> ids{};
    for (std::size_t i = 0; i < experts; ++i) {
        ids[i] = {i, (i * 7 + 11) % experts};
    }
    return ids;
}();

struct Scenario {
    const char* name;
    std::size_t accepted;
    bool abort;
};

void require_ok(dvr::Status status) {
    if (status != dvr::Status::ok) {
        std::fprintf(stderr, "Unexpected ledger status %d\n", static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

void run(dvr::SpecTransactionLedger& ledger, Scenario scenario,
         std::size_t first, std::size_t count) {
    for (std::size_t round = first; round < first + count; ++round) {
        ::require_ok(ledger.begin_round(round));
        for (std::size_t i = 0; i < steps; ++i) {
            const auto token = round * steps + i;
            ::require_ok(ledger.append_step(token, routes[token % experts]));
        }
        if (scenario.abort) {
            ledger.abort_all();
        } else {
            ::require_ok(ledger.commit(scenario.accepted));
        }
    }
}

void measure(Scenario scenario) {
    using Clock = std::chrono::steady_clock;
    static std::array<dvr::PageId, capacity> table, free_pages;
    std::array<dvr::KvHandle, window> ring{};
    std::array<dvr::ExpertStats, experts> cache{};
    std::array<dvr::UndoEntry, 33> log{};
    std::array<double, samples> timings{};
    std::uint64_t checksum = 0;
    for (auto& timing : timings) {
        dvr::SpecTransactionLedger ledger({table, free_pages, ring, cache, log}, page_size);
        constexpr auto prefill = window / steps;
        ::run(ledger, {"prefill", steps, false}, 0, prefill);
        ::run(ledger, scenario, prefill, warmup);
        const auto start = Clock::now();
        ::run(ledger, scenario, prefill + warmup, rounds);
        const auto stop = Clock::now();
        timing = std::chrono::duration<double, std::nano>(stop - start).count() / rounds;

        const auto state = ledger.state();
        const auto expected = window + (warmup + rounds) * scenario.accepted;
        if (state.target.seq_len != expected || state.draft.seq_len != expected ||
            state.cache.touch_count != 2 * expected || ledger.log_size() != 0) {
            std::exit(EXIT_FAILURE);
        }
        checksum += state.target.pages.size();
        for (const auto value : ring) {
            checksum += value;
        }
        for (const auto& stats : cache) {
            checksum += stats.last_used + stats.frequency;
        }
    }
    std::sort(timings.begin(), timings.end());
    const auto median = timings[samples / 2];
    std::printf("%-12s %9.2f ns/round  %7.3f Mrounds/s  checksum %llu\n",
                scenario.name, median, 1000.0 / median, static_cast<unsigned long long>(checksum));
}

} // namespace

int main() {
    std::printf("K=%zu, two touches/step, median of %zu x %zu rounds, %zu warm-up\n",
                steps, samples, rounds, warmup);
    ::measure({"commit(8)", steps, false});
    ::measure({"commit(3)", 3, false});
    ::measure({"commit(0)", 0, false});
    ::measure({"abort_all()", 0, true});
}
