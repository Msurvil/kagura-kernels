#include "check.hpp"
#include "think_loop/loop_guard.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace test {

std::size_t reference(const std::vector<think_loop::TokenId>& tokens,
                      const think_loop::LoopGuardConfig& config) {
    const auto n = tokens.size();
    for (std::size_t p = 1; p <= config.max_period && p * config.repetitions <= n; ++p) {
        const auto length = p * (config.repetitions - 1U);
        std::size_t i = 0;
        while (i < length && tokens[n - 1 - i] == tokens[n - 1 - i - p]) {
            ++i;
        }
        if (i == length) {
            return p;
        }
    }
    return 0;
}

std::uint32_t random_word(std::uint32_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

} // namespace test

int main() {
    using namespace think_loop;
    std::uint32_t seed = 1234567;
    for (const auto config : {LoopGuardConfig{256, 2}, LoopGuardConfig{256, 3},
                              LoopGuardConfig{13, 5}, LoopGuardConfig{4, 17}}) {
        LoopGuard guard(config);
        std::vector<TokenId> tokens;
        for (unsigned block = 0; block < 100; ++block) {
            if (block % 11 == 0) {
                tokens.clear();
                guard.reset();
            } else if (block % 7 == 0) {
                tokens.clear();
                CHECK(!guard.observe_token(1, {}, ContentKind::Structured));
            }
            std::array<TokenId, 256> motif{};
            const auto period = block % 9 == 0 ? 256U :
                1 + test::random_word(seed) % config.max_period;
            for (auto& id : motif) {
                id = test::random_word(seed) % (2 + block % 12);
            }
            for (unsigned i = 0; i < 1100; ++i) {
                const auto token = i < 230 || i % 397 == 0 ?
                    test::random_word(seed) % 8 : motif[i % period];
                tokens.push_back(token);
                const auto event = guard.observe_token(token);
                const auto exact = test::reference(tokens, config);
                CHECK(event.period == exact);
                CHECK(static_cast<bool>(event) == (exact != 0));
            }
        }
    }
    return 0;
}
