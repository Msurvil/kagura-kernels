#include "support.hpp"

int main() {
    dsna::SuffixIndex index;
    CHECK(index.lookup().size == 0);
    index.push(0);
    index.push(0);
    CHECK(index.lookup().size == 0);
    index.push(0);
    auto found = index.lookup();
    CHECK(found.size == 1);
    CHECK(found.entries[0].match_len == 2);
    CHECK(found.entries[0].recency_dist == 1);
    CHECK(test::equal(found.entries[0].tokens.view(), {0}));

    index.clear();
    const dsna::Token trace[]{9, 1, 2, 3, 5, 2, 3, 6, 1, 2, 3};
    index.append(trace);
    found = index.lookup(3);
    CHECK(found.size == 2);
    const auto& a = found.entries[0];
    const auto& b = found.entries[1];
    CHECK(a.match_len == 3 && a.recency_dist == 7 && a.freq_count == 1);
    CHECK(b.match_len == 2 && b.recency_dist == 4 && b.freq_count == 2);
    CHECK(test::equal(a.tokens.view(), {5, 2, 3}));
    CHECK(test::equal(b.tokens.view(), {6, 1, 2}));
    CHECK(index.lookup(0).size == 0);
    index.clear();
    CHECK(test::equal(a.tokens.view(), {5, 2, 3}));

    // (1,2) and (13720,4) occupy the same length-two hash bucket.
    const dsna::Token collision[]{1, 2, 9, 13720, 4, 7, 1, 2};
    index.append(collision);
    found = index.lookup(1);
    CHECK(found.size == 1 && found.entries[0].freq_count == 1);
    CHECK(test::equal(found.entries[0].tokens.view(), {9}));

    for (std::size_t n = 2; n <= 20; ++n) {
        index.clear();
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                index.push(99);
            }
            for (dsna::Token t = 0; t < n; ++t) {
                index.push(t);
            }
        }
        found = index.lookup();
        CHECK(found.size == 1);
        CHECK(found.entries[0].match_len == std::min(n, dsna::max_match));
        CHECK(found.entries[0].tokens.size == n + 1);
        CHECK(found.entries[0].tokens.data[0] == 99);
    }
}
