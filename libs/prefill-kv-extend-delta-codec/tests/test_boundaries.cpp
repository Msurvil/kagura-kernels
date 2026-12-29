#include "support.hpp"

#include <limits>
#include <numeric>

int main() {
    test::rejects([] { (void)kvextend::Prefix({}, {0, 1}); });
    test::rejects([] { (void)kvextend::Prefix({}, {1, 0}); });

    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    std::vector<kvextend::Token> request(49);
    std::iota(request.begin(), request.end(), max - 23);
    for (const kvextend::Layout layout : {kvextend::Layout{1, 1}, {2, 3}, {7, 2}, {16, 1},
                                         {16, 3}, {max, max}, {1, max}}) {
        for (std::size_t n = 1; n <= request.size(); ++n) {
            const auto tokens = std::span(request).first(n);
            const kvextend::Prefix cached(tokens, layout);
            const auto blocks = (n - 1) / layout.block_tokens + 1;
            CHECK(cached.block_hashes().size() == blocks);
            CHECK(cached.checkpoints().size() == n / layout.block_tokens / layout.checkpoint_blocks);
            for (std::size_t k = 0; k < n; ++k) {
                const auto kind = k == 0 ? kvextend::ReuseKind::ColdMiss : kvextend::ReuseKind::MidEditFork;
                const kvextend::BlockRange range{k / layout.block_tokens, blocks};
                const auto cut = cached.match(tokens.first(k));
                CHECK(cut.kind == kind && cut.invalidated == range);
                CHECK(cut.reused_tokens == k && cut.delta_tokens.empty());
                tokens[k] ^= max;
                const kvextend::Prefix indexed(tokens, layout);
                for (const auto& edit : {cached.match(tokens), cached.match(indexed)}) {
                    CHECK(edit.invalidated == range);
                    CHECK(edit.kind == kind);
                    CHECK(edit.reused_tokens == k);
                    CHECK(std::ranges::equal(edit.delta_tokens, tokens.subspan(k)));
                }
                tokens[k] ^= max;
            }
        }
    }

    std::vector<kvextend::Token> history(131072, 7);
    const kvextend::Prefix cached(history);
    for (std::size_t k : {0u, 127u, 128u, 1023u, 1024u, 65536u, 131071u}) {
        history[k] = 6;
        CHECK(cached.match(history).divergence_index() == k);
        CHECK(cached.match(kvextend::Prefix(history)).divergence_index() == k);
        history[k] = 7;
    }
}
