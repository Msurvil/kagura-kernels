#include "support.hpp"

using namespace ngram;
using test::put;

int main() {
    HotRowCache cache(test::exact(3, 16, Policy::lfu, 1, 10000));
    for (RowId id : {1, 2, 3}) put(cache, id);
    CHECK(cache.lookup(1));
    put(cache, 4); // Oldest frequency-one row was 2.
    CHECK(!cache.lookup(2));
    CHECK(cache.lookup(3));
    CHECK(cache.lookup(4));
    put(cache, 5); // Oldest frequency-two row was 1.
    CHECK(!cache.lookup(1));
    CHECK(cache.lookup(3));
    CHECK(cache.lookup(4));
    CHECK(cache.lookup(5));

    HotRowCache aged(test::exact(2, 16, Policy::lfu, 1, 8));
    put(aged, 11);
    put(aged, 12);
    for (int i = 0; i < 48; ++i) CHECK(aged.lookup(11));
    for (int i = 0; i < 64; ++i) CHECK(!aged.lookup(999));
    CHECK(aged.lookup(12));
    put(aged, 13);
    CHECK(!aged.lookup(11));
    CHECK(aged.lookup(12));
    CHECK(aged.lookup(13));

    HotRowCache saturated(test::exact(2, 16, Policy::lfu, 1, 2048));
    put(saturated, 21);
    put(saturated, 22);
    for (int i = 0; i < 400; ++i) {
        CHECK(saturated.lookup(21));
        CHECK(saturated.lookup(22));
    }
    CHECK(saturated.lookup(21));
    put(saturated, 23);
    CHECK(!saturated.lookup(22));
    CHECK(saturated.lookup(21));
}
