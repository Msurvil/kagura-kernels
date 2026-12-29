#include "test_common.hpp"

int main() {
    using namespace prefill;
    RadixPrefixCache cache({128, 0, {}});
    const test::Key first{0, 20, 30, 40, 50};
    const test::Key branch{0, 20, 30, 41, 51};
    const test::Key earlier{0, 20, 99};
    const test::Key later{0, 20, 30, 41, 52, 0xFFFFFFFFu};

    CHECK(cache.match(first) == Match{0, 0, 5});
    CHECK(cache.insert(first) == 5);
    CHECK(cache.stats().nodes == 1);
    CHECK(cache.match(Tokens(first).first(2)) == Match{2, 0, 0});
    CHECK(cache.match(branch) == Match{3, 0, 2});
    CHECK(cache.insert(branch) == 5);
    CHECK(cache.stats().nodes == 3);
    CHECK(cache.insert(earlier) == 3);
    CHECK(cache.insert(later) == 6);
    CHECK(cache.stats().nodes == 7);
    CHECK(cache.stats().ram_pages == 10);
    for (const auto& key : {first, branch, earlier, later}) {
        CHECK(cache.insert(key) == key.size());
        for (std::size_t i = 0; i <= key.size(); ++i) {
            const auto prefix = Tokens(key).first(i);
            CHECK(cache.insert(prefix) == i);
            CHECK(cache.match(prefix) == Match{i, 0, 0});
            test::check_restore(cache, prefix);
        }
    }
    CHECK(cache.stats().nodes == 7);
    CHECK(cache.residency(first) == Residency::InRam);
    CHECK(cache.residency(test::Key{30, 40}) == Residency::Evicted);
    CHECK(cache.check_invariants());
}
