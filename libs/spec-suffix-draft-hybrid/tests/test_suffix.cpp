#include "support.hpp"

#include <array>
#include <limits>

using namespace checks;

int main() {
    SuffixAutomaton sam(64);
    constexpr Token high = (std::numeric_limits<Token>::max)();
    constexpr auto unlimited = (std::numeric_limits<std::size_t>::max)();
    const std::array<Token, 2> pair{0, high};
    CHECK(sam.history().empty());
    CHECK(sam.query(pair, unlimited).match_len == 0);
    sam.extend(0);
    CHECK(sam.query(sam.history(), 1).tokens.empty());

    feed(sam, {high, 42, 0, high, 73, 0, high});
    const auto hit = sam.query(sam.history(), 3);
    CHECK(hit.match_len == 2);
    CHECK(hit.frequency == 2);
    CHECK(same(hit.tokens, {42, 0, high}));
    CHECK(hit.tokens.data() == sam.history().data() + 2);
    CHECK(sam.query(pair, unlimited).tokens.size() == 6);
    const auto metadata = sam.query(pair, 0);
    CHECK(metadata.tokens.empty());
    CHECK(metadata.match_len == 2);
    CHECK(metadata.frequency == 2);
    const std::array<Token, 3> external{123, 0, high};
    compare(sam, external, 3);
    const std::array<Token, 2> miss{0, 77};
    CHECK(sam.query(miss, 1).frequency == 0);
    CHECK(sam.query({}, 123).match_len == 0);

    sam.reset();
    feed(sam, {9, 9, 9, 9, 9});
    const auto overlap = sam.query(sam.history().last(2), 10);
    CHECK(overlap.match_len == 2);
    CHECK(overlap.frequency == 3);
    CHECK(same(overlap.tokens, {9, 9, 9}));
    CHECK(sam.query(sam.history(), 8).match_len == 4);
    CHECK(sam.query(sam.history(), 8).tokens.size() == 1);

    sam.reset();
    feed(sam, {5, 6, 7, 5, 6, 8, 5, 6, 7});
    const auto full = sam.query(sam.history(), 8);
    CHECK(full.match_len == 3);
    CHECK(full.frequency == 1);
    CHECK(same(full.tokens, {5, 6, 8, 5, 6, 7}));
}
