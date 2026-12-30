#include "check.hpp"
#include "think_loop/think_budget.hpp"

#include <algorithm>
#include <array>
#include <limits>

int main() {
    using namespace think_loop;
    constexpr std::array<TokenId, 3> sequence{5, 6, 7};
    auto sample = [](Phase phase) -> TokenId {
        return phase == Phase::Reasoning ? 0 : 1;
    };

    // Exhaust the short-budget state space against a closed-form partition.
    for (unsigned cap = 0; cap <= 9; ++cap) {
        for (unsigned reserve = 0; reserve <= 9; ++reserve) {
            for (unsigned length = 0; length <= sequence.size(); ++length) {
                ThinkBudgetController budget(0, {cap, reserve},
                    std::span<const TokenId>(sequence).first(length));
                for (unsigned total = 0; total <= 15; ++total) {
                    budget.reset(total);
                    const auto protected_tokens = (std::max)(reserve, 1U);
                    const bool fits = total >= protected_tokens + length;
                    const unsigned think = fits ?
                        (std::min)(cap, total - protected_tokens - length) : 0;
                    const unsigned close = fits ? length : 0;
                    for (unsigned i = 0; i < total; ++i) {
                        const auto expected = i < think ? Phase::Reasoning :
                            (i < think + close ? Phase::ClosingThink : Phase::Answering);
                        CHECK(budget.phase() == expected);
                        CHECK(budget.remaining_tokens() == total - i);
                        const TokenId token = i < think ? 0 :
                            (i < think + close ? sequence[i - think] : 1);
                        CHECK(budget.next(sample) == token);
                    }
                    CHECK(!budget.next(sample));
                    CHECK(budget.remaining_tokens() == 0);
                    CHECK(budget.think_tokens() == think);
                    CHECK(budget.phase() == Phase::Answering);
                    CHECK(total == 0 || total > think + close);
                }
            }
        }
    }
    constexpr auto maximum = (std::numeric_limits<std::uint64_t>::max)();
    ThinkBudgetController overflow(maximum, {maximum, maximum}, sequence);
    CHECK(overflow.phase() == Phase::Answering);
    CHECK(overflow.next(sample) == 1);
    ThinkBudgetController exact(maximum, {maximum, maximum - 4}, sequence);
    CHECK(exact.next(sample) == 0);
    CHECK(exact.phase() == Phase::ClosingThink);
    CHECK(exact.next(sample) == 5);
    CHECK(exact.next(sample) == 6);
    CHECK(exact.next(sample) == 7);
    CHECK(exact.remaining_tokens() == maximum - 3 - 1);
    CHECK(exact.phase() == Phase::Answering);
    return 0;
}
