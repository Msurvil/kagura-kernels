#include "check.hpp"
#include "trace_dedup/dedup.hpp"

#include <algorithm>
#include <array>
#include <cmath>

using namespace trace_dedup;

int main() {
    const Trace records[] = {
        {"z", "a b c d e f g h", 5},
        {"b", "a b c d e f g h i j", 8},
        {"c", "c d e f g h i j", 9},
        {"a", "a /* omit */ b c d e f g h", 9},
        {"k", "c d e f g h i j // same", 1},
        {"x", "unrelated", 42},
        {"d", "# empty", 0},
        {"e", "  ", -2},
    };
    Config config;
    config.shingling.k = 1;
    config.bands = 1;
    config.rows = 128;
    std::vector<Match> pairs;
    const auto found = Deduplicator(config).detect(records, [&](Match pair) { pairs.push_back(pair); });
    CHECK(found.exact_of == std::vector<std::size_t>{3, 1, 2, 3, 2, 5, 6, 6});
    CHECK(found.cluster_of == std::vector<std::size_t>{3, 3, 3, 3, 3, 5, 6, 6});
    CHECK(found.stats.exact_duplicates == 3);
    CHECK(found.stats.clusters == 3);
    CHECK(found.stats.lsh_matches == 0 && found.stats.prefix_matches == 2);
    CHECK(pairs.size() == 2);
    for (const auto& pair : pairs) {
        CHECK(pair.source == Source::prefix && pair.similarity == 0.8);
        CHECK(pair.right == 1 && (pair.left == 2 || pair.left == 3));
    }

    config.threshold = std::nextafter(0.8, 1.0);
    CHECK(Deduplicator(config).detect(records).stats.clusters == 5);
    config.threshold = 0.8;
    config.bands = 128;
    config.rows = 1;
    const auto wide = Deduplicator(config).detect(records);
    CHECK(wide.cluster_of == found.cluster_of);
    CHECK(wide.stats.lsh_matches == 2);
    CHECK(wide.stats.lsh_candidates == 3); // A-C shares bands but has J = 0.6.
    CHECK(wide.stats.prefix_matches == 0);

    const Trace same_set[] = {{"z", "a b c"}, {"a", "c b a a"}};
    config.threshold = 1;
    const auto identity = Deduplicator(config).detect(same_set);
    CHECK(identity.stats.exact_duplicates == 0);
    CHECK(identity.stats.lsh_candidates == 1 && identity.stats.lsh_matches == 1);
    CHECK(identity.cluster_of == std::vector<std::size_t>{1, 1});

    config.shingling = {5, Unit::byte};
    config.threshold = 0.5;
    const Trace byte_pair[] = {{"a", "abcdefg"}, {"b", "bcdefgh"}};
    CHECK(Deduplicator(config).detect(byte_pair).stats.clusters == 1);
    config.threshold = std::nextafter(0.5, 1.0);
    CHECK(Deduplicator(config).detect(byte_pair).stats.clusters == 2);
}
