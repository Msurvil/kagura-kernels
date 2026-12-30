#include "support.hpp"

#include <bit>

int main() {
    constexpr dpo::PreferencePair pair{42, 125, 100, 2.0, 1.0, -4.0, -9.0, -7.0, -8.0};
    static_assert(pair.length_diff() == 25 && pair.win() == 1.0);
    const auto result = dpo::reward(pair, {0.25, 0.0625});
    CHECK(result.delta_r == 1.0);
    CHECK(result.adjusted == -0.5625);
    CHECK(dpo::reward(pair).delta_r == 0.4);
    CHECK(dpo::reward(pair).adjusted == 0.4);

    const dpo::PreferencePair swapped{42, 100, 125, 1.0, 2.0, -9.0, -4.0, -8.0, -7.0};
    const auto inverse = dpo::reward(swapped, {0.25, 0.0625});
    CHECK(inverse.delta_r == -result.delta_r);
    CHECK(inverse.adjusted == -result.adjusted);

    // Large common offsets would lose the unit residual under reassociation.
    const dpo::PreferencePair offset{0, 1, 1, 0, 0, -1e20, -2.0, -1e20, -3.0};
    CHECK(dpo::reward(offset, {1.0}).delta_r == -1.0);
    constexpr auto max_len = std::numeric_limits<std::uint32_t>::max();
    constexpr auto extreme = test::row(0, 0.0, 0, max_len);
    static_assert(extreme.length_diff() == -4294967295LL);
    CHECK(dpo::reward(extreme, {0.5, 1.0}).adjusted == 4294967295.0);

    for (int i = 1; i <= 4096; ++i) {
        const double x = static_cast<double>(i);
        const dpo::PreferencePair p{0, 10, 3, 0, 0, -x / 13, -x / 97, -x / 17, -x / 47};
        const double reference = 0.17 * ((p.logp_chosen - p.ref_logp_chosen) -
                                         (p.logp_rejected - p.ref_logp_rejected));
        const auto evaluated = dpo::reward(p, {0.17, 0.003});
        CHECK(std::bit_cast<std::uint64_t>(evaluated.delta_r) == std::bit_cast<std::uint64_t>(reference));
        CHECK(evaluated.adjusted == reference - 0.003 * 7.0);
    }
}
