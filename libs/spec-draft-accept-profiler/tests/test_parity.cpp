#include "spec_draft/profiler.hpp"
#include "check.hpp"

#include <random>
#include <vector>

using namespace spec_draft;

namespace {

double window_rate(std::span<const Round> rounds) {
    std::size_t successes = 0, trials = 0;
    for (auto& r : rounds) {
        successes += r.accepted_len;
        trials += std::min(r.draft_len, r.committed());
    }
    CHECK(trials != 0);
    return static_cast<double>(successes) / static_cast<double>(trials);
}

void compare(const RoundProfiler& p, std::span<const Round> rounds) {
    std::array<Position, max_depth + 1> counts{};
    std::array<std::uint64_t, max_depth + 1> histogram{};
    std::uint64_t committed = 0;
    std::uint64_t elapsed = 0;
    double mean = 0;
    const auto alpha = window_rate(rounds);
    for (const auto& r : rounds) {
        ++histogram[r.accepted_len];
        committed += r.committed();
        elapsed += r.t_draft_us + r.t_verify_us + r.t_io_us + r.t_rollback_us;
        double power = 1.0;
        double expected = 1.0;
        for (std::size_t i = 1; i <= r.draft_len; ++i) {
            ++counts[i].offered;
            counts[i].reached += (r.accepted_len >= i - 1);
            counts[i].accepted += (r.accepted_len >= i);
            power *= alpha;
            expected += power;
        }
        mean += expected;
    }
    const auto analysis = p.analyze();
    CHECK(near(analysis.fitted_alpha, alpha));
    CHECK(near(analysis.geometric_mean_committed, mean / static_cast<double>(rounds.size()), 1e-12));
    CHECK(p.totals().committed() == committed && p.totals().time.total_us() == elapsed);
    CHECK(near(p.speedup(), 120.0 * static_cast<double>(committed) / static_cast<double>(elapsed)));
    for (std::size_t i = 0; i <= max_depth; ++i) {
        if (i < p.by_accepted().size()) CHECK(p.by_accepted()[i].rounds == histogram[i]);
        const auto& pos = analysis.positions[i];
        CHECK(pos.offered == counts[i].offered);
        CHECK(pos.reached == counts[i].reached);
        CHECK(pos.accepted == counts[i].accepted);
    }
}

} // namespace

int main() {
    constexpr std::size_t width = 37;
    RoundProfiler p({120, width, 0.3});
    std::vector<Round> history;
    std::mt19937 rng(94437);
    for (std::size_t i = 0; i < 5000; ++i) {
        const std::size_t k = rng() % (max_depth + 1);
        const bool high = (i / 101) % 2 == 0;
        const std::size_t a = high ? rng() % (k + 1) : rng() % (std::min(k, std::size_t{1}) + 1);
        history.push_back({k, a, rng() % 100, rng() % 300, rng() % 80, rng() % 25, high ? "A" : "B"});
        CHECK(p.ingest(history.back()) == Status::ok);
        if (history.size() >= 2 * width) {
            const auto both = std::span<const Round>(history).last(2 * width);
            const auto delta = window_rate(both.last(width)) - window_rate(both.first(width));
            CHECK(p.drift().ready && near(p.drift().delta, delta));
            const auto signal = delta >= 0.3 ? Direction::rise :
                                delta <= -0.3 ? Direction::fall : Direction::steady;
            CHECK(p.drift().direction == signal);
        }
        if (i % 211 == 0) compare(p, history);
    }
    compare(p, history);
    CHECK(p.drift().rises && p.drift().falls);
}
