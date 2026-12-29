#include "support.hpp"

#include <limits>

int main() {
    dsna::SuffixIndex index;
    constexpr auto last = std::numeric_limits<dsna::Token>::max();
    for (std::size_t i = 0; i < 2 * dsna::window + 9; ++i) {
        index.push(last);
    }
    CHECK(index.size() == dsna::window);
    auto result = index.lookup();
    CHECK(result.size == dsna::max_candidates);
    for (std::size_t i = 0; i < result.size; ++i) {
        const auto& c = result.entries[i];
        CHECK(c.match_len == dsna::max_match);
        CHECK(c.freq_count == dsna::window - dsna::max_match);
        CHECK(c.recency_dist == i + 1 && c.tokens.size == i + 1);
        CHECK(c.tokens.data[i] == last);
    }

    // An occurrence exactly at the left edge is valid for one more push.
    index.clear();
    index.push(1);
    index.push(2);
    for (std::size_t i = 0; i < dsna::window - 4; ++i) {
        index.push(7);
    }
    index.push(1);
    index.push(2);
    result = index.lookup(1000);
    CHECK(result.size == 1);
    CHECK(result.entries[0].recency_dist == dsna::window - 2);
    CHECK(result.entries[0].tokens.size == dsna::max_draft);
    index.push(7);
    result = index.lookup();
    CHECK(result.size == 1 && result.entries[0].match_len == 2);

    // The old key and its continuation span cross the end of the ring.
    for (std::size_t offset : {1u, 15u, 17u, 31u}) {
        index.clear();
        for (std::size_t i = 0; i < dsna::window - offset; ++i) {
            index.push(0);
        }
        for (dsna::Token t = 1; t <= 48; ++t) {
            index.push(t);
        }
        for (dsna::Token t = 1; t <= 16; ++t) {
            index.push(t);
        }
        result = index.lookup();
        CHECK(result.size == 1);
        CHECK(result.entries[0].match_len == 16);
        CHECK(result.entries[0].recency_dist == 48);
        for (std::size_t i = 0; i < dsna::max_draft; ++i) {
            CHECK(result.entries[0].tokens.data[i] == i + 17);
        }
    }
}
