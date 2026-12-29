#include "support.hpp"

namespace test {

using kvextend::Token;

void scenario(std::vector<Token> old, std::vector<Token> request,
              kvextend::ReuseKind kind, std::size_t k, kvextend::BlockRange invalidated) {
    kvextend::Prefix cached(old, {4, 2});
    const kvextend::Prefix indexed(request, cached.layout());
    const kvextend::Prefix other_layout(request, {3, 1});
    const auto raw = cached.match(request);
    CHECK(raw.delta_tokens.data() == std::span(request).subspan(k).data());
    const auto fast = cached.match(indexed);
    CHECK(fast.delta_tokens.data() == indexed.tokens().subspan(k).data());
    const auto other = cached.match(other_layout);
    const auto committed = cached.extend(request);
    CHECK(committed.delta_tokens.data() == cached.tokens().subspan(k).data());
    for (const auto& result : {raw, fast, other, committed}) {
        CHECK(result.kind == kind);
        CHECK(result.divergence_index() == k);
        CHECK(result.reused_tokens == k);
        CHECK(result.invalidated == invalidated);
        CHECK(std::ranges::equal(result.delta_tokens, std::span(request).subspan(k)));
    }
    test::same_prefix(cached, indexed);
}

} // namespace test

int main() {
    using enum kvextend::ReuseKind;
    const std::vector<kvextend::Token> old{1, 2, 3, 4, 5, 6, 7, 8, 9};
    test::scenario({}, {}, ExactHit, 0, {0, 0});
    test::scenario({}, old, ColdMiss, 0, {0, 0});
    test::scenario(old, {}, ColdMiss, 0, {0, 3});
    test::scenario(old, old, ExactHit, 9, {3, 3});
    test::scenario(old, {1, 2, 3, 4, 5, 6, 7, 8, 9, 0}, PureExtend, 9, {3, 3});
    test::scenario(old, {1, 2, 3, 4}, MidEditFork, 4, {1, 3});
    test::scenario(old, {1, 2, 3, 4, 5, 6}, MidEditFork, 6, {1, 3});
    test::scenario(old, {1, 2, 3, 4, 5, 6, 7, 8, 0}, MidEditFork, 8, {2, 3});
    test::scenario(old, {1, 2, 3, 0, 5, 6, 7, 8, 9}, MidEditFork, 3, {0, 3});
    test::scenario(old, {0, 2, 3, 4, 5, 6, 7, 8, 9}, ColdMiss, 0, {0, 3});

    // Keep all anchors identical while changing a token in non-const storage.
    // This simulates simultaneous anchor collisions without a test-only API.
    const kvextend::Prefix reference(old, {2, 2});
    kvextend::Prefix stale = reference;
    const_cast<kvextend::Token*>(stale.tokens().data())[3] = 0;
    CHECK(reference.match(stale).reused_tokens == 3);
    CHECK(stale.match(old).reused_tokens == 3);
    CHECK(reference.match(stale).invalidated == kvextend::BlockRange{1, 5});

    kvextend::Prefix self(old, {2, 2});
    CHECK(self.extend(self.tokens()).kind == ExactHit);
    CHECK(self.extend(self.tokens().first(6)).kind == MidEditFork);
    const auto shifted = self.extend(self.tokens().subspan(1));
    CHECK(shifted.kind == ColdMiss);
    CHECK(std::ranges::equal(shifted.delta_tokens, std::span(old).subspan(1, 5)));
}
