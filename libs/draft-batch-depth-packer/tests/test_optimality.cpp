#include "check.hpp"

#include <algorithm>
#include <functional>

namespace {

using Score = std::uint64_t;
constexpr std::size_t count = 4;
constexpr std::size_t depth = 4;
using Scores = std::array<std::array<Score, depth + 1>, count>;
using Best = std::array<Score, count * depth + 1>;

void enumerate(const Scores& gains, const std::array<std::size_t, count>& limits,
               std::size_t i, std::size_t used, Score value, Best& best) {
    if (i == count) {
        best[used] = (std::max)(best[used], value);
        return;
    }
    for (std::size_t k = 0; k <= limits[i]; ++k) {
        ::enumerate(gains, limits, i + 1, used + k, value + gains[i][k], best);
    }
}

} // namespace

int main() {
    using namespace draft_batch;
    test::Random rng{0x9263bc15U};
    std::array<Token, depth> tokens{};
    for (int trial = 0; trial < 500; ++trial) {
        std::array<Request, count> requests{};
        std::array<std::array<std::uint16_t, depth>, count> predictions{};
        std::array<std::size_t, count> limits{};
        Scores gains{};
        std::size_t available = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto k = rng.next() % (depth + 1);
            limits[i] = k;
            available += k;
            auto& p = predictions[i];
            auto prior = static_cast<std::uint16_t>(rng.next() % 65536U);
            if (trial % 3 == 0) {
                prior = 1;
            }
            for (std::size_t j = 0; j < k; ++j) {
                p[j] = static_cast<std::uint16_t>(rng.next() % 10001U);
            }
            std::sort(p.begin(), p.end(), std::greater<>{});
            for (std::size_t j = 0; j < k; ++j) {
                gains[i][j + 1] = gains[i][j] + static_cast<Score>(prior) * p[j];
            }
            requests[i] = Request{static_cast<SequenceId>(i), 0, std::span{tokens}.first(k),
                                  true, 0, std::span{p}.first(k), prior};
        }
        Best best{};
        ::enumerate(gains, limits, 0, 0, 0, best);
        for (std::size_t extra = 0; extra <= available; ++extra) {
            DepthPlan plan;
            CHECK(BatchDepthBudgeter::plan(requests, count + extra, plan) == Status::ok);
            CHECK(plan.total_slots == count + extra);
            std::size_t used = 0;
            Score value = 0;
            for (std::size_t i = 0; i < count; ++i) {
                CHECK(plan.depths[i] <= limits[i]);
                used += plan.depths[i];
                value += gains[i][plan.depths[i]];
            }
            CHECK(used == extra);
            CHECK(value == best[extra]);
        }
    }
}
