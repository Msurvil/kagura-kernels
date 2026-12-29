#include "test_support.hpp"

#include <random>

int main() {
    // Compare every hit to an independent, ordered list under high churn.
    std::minstd_rand random(7607);
    for (std::size_t cap : {1, 2, 3, 8, 31}) {
        dm::TransitionCounter counter({.vocabulary_size = 120, .bigram_capacity = cap,
            .trigram_capacity = 0, .rank = 1, .half_life = 0});
        const auto bytes = counter.stats().storage_bytes;
        std::vector<dm::Token> recency;
        for (int step = 0; step < 25000; ++step) {
            const dm::Token key = static_cast<dm::Token>(random() % (cap * 3));
            auto found = std::find(recency.begin(), recency.end(), key);
            if (random() % 2 == 0) {
                auto bias = counter.lookup({0, key});
                CHECK(!bias.trigram_hit());
                CHECK(bias.bigram_hit() == (found != recency.end()));
                if (!bias.bigram_hit()) {
                    continue;
                }
                CHECK(bias.entries().front().token == key + 1);
            } else {
                test::feed(counter, {key, key + 1});
            }
            if (found != recency.end()) {
                recency.erase(found);
            }
            recency.push_back(key);
            if (recency.size() > cap) {
                recency.erase(recency.begin());
            }
            const auto stats = counter.stats();
            CHECK(stats.bigram_rows == recency.size() && stats.trigram_rows == 0);
            CHECK(stats.storage_bytes == bytes);
        }
    }

    dm::TransitionCounter trigrams({.vocabulary_size = 10, .bigram_capacity = 0,
        .trigram_capacity = 2, .rank = 2});
    test::feed(trigrams, {1, 2, 3});
    test::feed(trigrams, {2, 1, 4});
    const auto snapshot = trigrams.lookup({1, 2});
    CHECK(!snapshot.bigram_hit() && snapshot.trigram_hit());
    test::feed(trigrams, {5, 2, 0});
    CHECK(!trigrams.lookup({2, 1}).trigram_hit());
    CHECK(trigrams.lookup({1, 2}).trigram_hit());
    test::feed(trigrams, {6, 2, 1});
    test::feed(trigrams, {7, 2, 2});
    CHECK(!trigrams.lookup({1, 2}).trigram_hit());
    CHECK(snapshot.entries().front().token == 3 && snapshot.delta(3) > 0);
}
