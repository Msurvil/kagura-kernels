#include "spec_suffix/hybrid_draft_router.hpp"
#include "support.hpp"

#include <array>

using namespace checks;

int main() {
    SuffixAutomaton sam(64);
    feed(sam, {1, 2, 3, 4, 1, 2, 3, 4});
    std::array<Token, 6> output{};
    std::size_t calls = 0;
    auto neural = [&](std::span<const Token> context, std::span<const Token> prefix,
                      std::span<Token> destination) {
        ++calls;
        CHECK(context.size() + prefix.size() > 0);
        const Token last = prefix.empty() ? context.back() : prefix.back();
        for (std::size_t i = 0; i < destination.size(); ++i) {
            destination[i] = last + static_cast<Token>(i) + 1;
        }
        return destination.size();
    };

    HybridDraftRouter basic({}, neural);
    const auto hit = basic.draft(sam, output);
    CHECK(hit.source == Source::suffix);
    CHECK(hit.match_len == 4);
    CHECK(hit.frequency == 1);
    CHECK(hit.confidence == 0.4);
    CHECK(same(hit.tokens, {1, 2, 3, 4}));
    CHECK(hit.tokens.data() == output.data());
    CHECK(calls == 0);
    basic.finish(3, 4);

    const std::array<Token, 4> short_match{99, 2, 3, 4};
    const auto fallback = basic.draft(sam, short_match, output);
    CHECK(fallback.match_len == 3);
    CHECK(fallback.source == Source::neural);
    CHECK(fallback.suffix_tokens == 0);
    CHECK(same(fallback.tokens, {5, 6, 7, 8, 9, 10}));
    basic.finish(1, 1);

    RouterConfig config;
    config.min_confidence = 0.41;
    HybridDraftRouter strict(config, neural);
    const auto gated = strict.draft(sam, output);
    CHECK(gated.source == Source::neural);
    CHECK(gated.match_len == 4);
    strict.finish(0, 1);
    CHECK(calls == 2);

    config.blend = true;
    config.min_confidence = 0.4;
    config.max_match_len = 4;
    HybridDraftRouter blended(config, neural);
    const std::array<Token, 7> remote{5, 6, 7, 2, 3, 4, 1};
    const auto mix = blended.draft(sam, remote, output);
    CHECK(mix.source == Source::blended);
    CHECK(mix.suffix_tokens == 3);
    CHECK(same(mix.tokens, {2, 3, 4, 5, 6, 7}));
    CHECK(calls == 3);
    blended.finish(5, 6);

    feed(sam, {1, 2, 3, 4});
    const auto limited = blended.draft(sam, output);
    CHECK(limited.match_len == 4);
    CHECK(limited.frequency == 2);
    CHECK(limited.source == Source::suffix);
    CHECK(same(limited.tokens, {1, 2, 3, 4, 1, 2}));
    CHECK(calls == 3);
    blended.finish(6, 6);

    const auto empty = blended.draft(sam, {});
    CHECK(empty.source == Source::none);
    CHECK(empty.tokens.empty());
    CHECK(calls == 3);
    blended.finish(0, 0);
}
