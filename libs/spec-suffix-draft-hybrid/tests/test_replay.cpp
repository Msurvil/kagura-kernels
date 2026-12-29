#include "spec_suffix/hybrid_draft_router.hpp"
#include "support.hpp"

#include <array>
#include <string_view>

using namespace checks;

int main() {
    constexpr std::size_t capacity = 257;
    constexpr std::size_t budget = 9;
    constexpr std::string_view line = "buffer[row] = buffer[row] + step;\n";
    std::array<Token, 8192> tokens{};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = (i % 53 == 0) ? static_cast<Token>(i) : static_cast<Token>(line[i % line.size()]);
    }
    // During this run the longest previous suffix ends one token before
    // the live tail, forcing a partial suffix draft even with a wide budget.
    std::fill_n(tokens.begin(), 16, 7U);
    const std::span<const Token> stream(tokens);
    SuffixAutomaton sam(capacity);
    RouterConfig config;
    config.max_match_len = 15;
    config.min_confidence = 0.0;
    config.blend = true;

    std::size_t pos = 0;
    std::span<const Token> expected_prefix{};
    std::size_t calls = 0;
    HybridDraftRouter router(config, [&](auto context, auto prefix, auto destination) {
        ++calls;
        CHECK(context.data() == stream.data());
        CHECK(context.size() == pos);
        CHECK(std::ranges::equal(prefix, expected_prefix));
        CHECK(prefix.size() + destination.size() == (std::min)(budget, stream.size() - pos));
        const auto count = (std::min)(std::size_t{3}, destination.size());
        for (std::size_t i = 0; i < count; ++i) {
            const auto offset = pos + prefix.size() + i;
            destination[i] = stream[offset] ^ static_cast<Token>(offset % 7 == 0);
        }
        return count;
    });

    std::size_t suffix_accepted = 0;
    std::size_t neural_accepted = 0;
    std::size_t blends = 0;
    std::size_t hits = 0;
    while (pos < stream.size()) {
        const auto context = stream.first(pos);
        const auto retained = context.last(pos ? 1 + (pos - 1) % capacity : 0);
        CHECK(std::ranges::equal(sam.history(), retained));
        const auto window = context.last((std::min)(pos, config.max_match_len));
        const std::size_t k = (std::min)(budget, stream.size() - pos);
        const auto match = naive(retained, window, k);
        expected_prefix = match.match_len >= config.min_match_len ? match.tokens
                                                                  : std::span<const Token>{};

        std::array<Token, budget + 1> out{};
        out.fill(0xFFFFFFFFU);
        const auto draft = router.draft(sam, context, std::span(out).first(k));
        CHECK(draft.match_len == match.match_len);
        CHECK(draft.frequency == match.frequency);
        CHECK(draft.suffix_tokens == expected_prefix.size());
        CHECK(std::ranges::equal(draft.tokens.first(draft.suffix_tokens), expected_prefix));
        CHECK(draft.tokens.size() == (std::min)(expected_prefix.size() + 3, k));
        CHECK(out[draft.tokens.size()] == 0xFFFFFFFFU);
        if (draft.source == Source::blended) {
            ++blends;
        }
        if (!expected_prefix.empty()) {
            ++hits;
        }
        std::size_t accepted = 0;
        while (accepted < draft.tokens.size() && draft.tokens[accepted] == stream[pos + accepted]) {
            if (accepted < expected_prefix.size()) {
                ++suffix_accepted;
            } else {
                ++neural_accepted;
            }
            ++accepted;
        }
        const auto emitted = (std::min)(accepted + 1, stream.size() - pos);
        for (Token token : stream.subspan(pos, emitted)) {
            sam.extend(token);
        }
        pos += emitted;
        router.finish(accepted, emitted);
    }
    const auto& stats = router.telemetry();
    CHECK(stats.emitted == stream.size());
    CHECK(stats.neural.rounds == calls);
    CHECK(stats.suffix.rounds == hits);
    CHECK(stats.rounds + blends == hits + calls);
    CHECK(stats.suffix.accepted == suffix_accepted);
    CHECK(stats.neural.accepted == neural_accepted);
    CHECK(blends > 0);
    CHECK(hits > blends);
    CHECK(calls > blends);
}
