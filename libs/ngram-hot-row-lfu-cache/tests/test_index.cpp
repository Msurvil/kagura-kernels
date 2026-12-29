#include "support.hpp"
#include "../src/detail.hpp"

#include <algorithm>

using namespace ngram;

int main() {
    constexpr std::size_t n = 16;
    HotRowCache cache(test::exact(n, 16, Policy::lfu, 1, 1000000));
    std::array<RowId, n> keys{};
    RowId next = 0;
    for (unsigned round = 0; round < 500; ++round) {
        // Force wraparound, with home positions interleaved inside the cluster.
        for (std::size_t i = 0; i < n; ++i) {
            const auto home = (30 + i % 4) % 32;
            while (((detail::mix(next) >> 32) & 31) != home) ++next;
            keys[i] = next++;
            test::put(cache, keys[i]);
            for (int hit = 0; hit < 64; ++hit) CHECK(cache.lookup(keys[i]));
        }
        // All frequencies are saturated. Change the LRU order to make
        // the next round remove entries from different probe positions.
        std::rotate(keys.begin(), keys.begin() + round % n, keys.end());
        for (auto id : keys) CHECK(test::matches(cache.lookup(id), test::row<16>(id)));
    }
}
