#include "support.hpp"

using namespace ngram;
using test::put;

int main() {
    HotRowCache cache(test::exact(4, 16, Policy::w_tinylfu, 1, 1000));
    for (RowId id : {1, 2, 3, 4}) put(cache, id);
    auto pinned = cache.lookup(1);
    CHECK(cache.lookup(2));
    CHECK(cache.lookup(3)); // Demotes 1 from protected to probation.
    for (int i = 0; i < 10; ++i) CHECK(cache.lookup(4));
    CHECK(cache.insert(5, test::row<16>(5)) == InsertResult::busy);
    CHECK(test::matches(pinned, test::row<16>(1)));
    CHECK(!cache.lookup(5));
    pinned.reset();
    put(cache, 5);
    CHECK(!cache.lookup(1));
    for (RowId id : {2, 3, 4, 5}) CHECK(cache.lookup(id));

    HotRowCache ties(test::exact(2, 16, Policy::w_tinylfu));
    put(ties, 1);
    put(ties, 2);
    put(ties, 3); // Both estimates zero. The incumbent wins.
    CHECK(!ties.lookup(2));
    CHECK(ties.lookup(1));
    CHECK(ties.lookup(3));

    // Record misses before filling the window. Sketches must include them.
    HotRowCache misses(test::exact(2, 16, Policy::w_tinylfu));
    put(misses, 1);
    for (int i = 0; i < 4; ++i) CHECK(!misses.lookup(2));
    put(misses, 2);
    put(misses, 3);
    CHECK(!misses.lookup(1));
    CHECK(misses.lookup(2));

    for (const bool age : {false, true}) {
        HotRowCache aged(test::exact(2, 16, Policy::w_tinylfu, 1, age ? 8 : 1000));
        put(aged, 11);
        put(aged, 12);
        for (int i = 0; i < 32; ++i) CHECK(aged.lookup(11));
        for (int i = 0; i < 48; ++i) CHECK(!aged.lookup(999));
        CHECK(aged.lookup(12));
        put(aged, 13);
        CHECK(static_cast<bool>(aged.lookup(11)) != age);
        CHECK(static_cast<bool>(aged.lookup(12)) == age);
        CHECK(aged.lookup(13));
    }
}
