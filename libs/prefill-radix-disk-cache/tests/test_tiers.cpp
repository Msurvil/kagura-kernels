#include "test_common.hpp"

int main() {
    using namespace prefill;
    test::TempSlab temp;
    const test::Key a{1, 2}, b{3, 4}, c{5, 6}, d{7, 8}, e{9, 10};
    {
        RadixPrefixCache cache({4, 4, temp.path});
        cache.insert(a);
        cache.insert(b);
        CHECK(cache.match(a).hits() == 2);
        cache.insert(c);
        CHECK(cache.residency(b) == Residency::OnDisk);
        CHECK(cache.residency(a) == Residency::InRam);
        cache.insert(d);
        CHECK(cache.match(b) == Match{0, 2, 0});
        cache.insert(e);
        CHECK(cache.residency(a) == Residency::Evicted);
        CHECK(cache.residency(b) == Residency::OnDisk);
        CHECK(cache.residency(c) == Residency::OnDisk);
        CHECK(cache.promote(b) == 2);
        CHECK(cache.residency(d) == Residency::OnDisk);
        CHECK(cache.residency(e) == Residency::InRam);
        CHECK(cache.stats().nodes == 4);
        CHECK(cache.stats().evicted_pages == 2);
        CHECK(cache.stats().demoted_pages == 8);
        CHECK(cache.stats().promoted_pages == 2);
        CHECK(std::filesystem::file_size(temp.path) == 4 * sizeof(Token));
        for (const auto& key : {b, c, d, e}) test::check_restore(cache, key);
        CHECK(cache.check_invariants());
    }
    {
        RadixPrefixCache cache({2, 2, temp.path});
        cache.insert(a);
        cache.insert(b);
        CHECK(cache.residency(a) == Residency::OnDisk);
        const test::Key extended{1, 2, 3, 4};
        CHECK(cache.insert(extended) == 4);
        CHECK(cache.match(extended) == Match{2, 2, 0});
        test::check_restore(cache, extended);
        CHECK(cache.check_invariants());
    }
    {
        RadixPrefixCache cache({4, 3, temp.path});
        const test::Key shared{1, 2, 3, 4}, fork{1, 2, 5, 6}, other{7, 8, 9, 10};
        cache.insert(shared);
        cache.insert(fork);
        CHECK(cache.match(shared) == Match{2, 2, 0});
        CHECK(cache.match(fork) == Match{4, 0, 0});
        cache.insert(other);
        // The RAM frontier can retreat past a disk child. On disk the child
        // has to leave before its parent can be trimmed.
        CHECK(cache.match(shared) == Match{0, 2, 2});
        CHECK(cache.match(fork) == Match{0, 3, 1});
        CHECK(cache.stats().ram_pages == 4);
        CHECK(cache.stats().disk_pages == 3);
        CHECK(cache.check_invariants());
        cache.insert(test::Key{11, 12, 13, 14});
        CHECK(cache.match(fork).hits() == 0);
        CHECK(cache.match(other) == Match{0, 3, 1});
        CHECK(cache.stats().nodes == 2);
        CHECK(cache.check_invariants());
    }
}
