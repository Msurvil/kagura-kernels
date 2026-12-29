#include "test_common.hpp"

int main() {
    using namespace prefill;
    test::TempSlab temp;
    const test::Key a{1, 2, 3, 4, 5, 6}, b{1, 2, 7, 8}, c{9, 10, 11, 12};
    RadixPrefixCache::Pin survivor;
    {
        RadixPrefixCache cache({4, 3, temp.path});
        cache.insert(a);
        auto whole = cache.pin(a);
        auto partial = cache.pin(Tokens(a).first(3));
        auto overlap = cache.pin(b);
        CHECK(whole.size() == 6);
        CHECK(partial.size() == 3);
        CHECK(overlap.size() == 2);
        CHECK(cache.stats().pinned_ram_pages == 4);
        CHECK(cache.stats().pinned_disk_pages == 2);
        CHECK(cache.insert(b) == 3);
        CHECK(cache.insert(c) == 1);
        CHECK(cache.match(a) == Match{4, 2, 0});
        CHECK(cache.check_invariants());
        whole.reset();
        whole.reset();
        CHECK(cache.stats().pinned_ram_pages == 3);
        CHECK(cache.stats().pinned_disk_pages == 0);
        CHECK(cache.promote(c) == 1);
        CHECK(cache.insert(c) == 4);
        CHECK(cache.match(a).hits() == 3);
        CHECK(cache.check_invariants());
        survivor = std::move(partial);
        CHECK(!partial.size());
        CHECK(survivor.size() == 3);
        overlap = std::move(survivor);
        CHECK(cache.stats().pinned_ram_pages == 3);
        survivor = std::move(overlap);
    }
    survivor.reset();
    {
        RadixPrefixCache cache({4, 4, temp.path});
        cache.insert(c);
        cache.insert(b);
        auto pin = cache.pin(c);
        auto second = cache.pin(Tokens(c).first(1));
        auto blocker = cache.pin(Tokens(b).first(2));
        CHECK(cache.promote(c) == 2);
        CHECK(cache.stats().pinned_ram_pages == 4);
        CHECK(cache.stats().pinned_disk_pages == 2);
        CHECK(cache.insert(test::Key{20, 21, 22, 23}) == 2);
        CHECK(cache.match(c) == Match{2, 2, 0});
        CHECK(cache.check_invariants());
        pin.reset();
        CHECK(cache.stats().pinned_ram_pages == 3);
        CHECK(cache.stats().pinned_disk_pages == 0);
        CHECK(cache.check_invariants());
    }
}
