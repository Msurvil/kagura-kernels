#include "test_common.hpp"

#include <limits>

int main() {
    using namespace prefill;
    test::TempSlab temp;
    const test::Key seq{0, 1, 2, 3, 4};
    constexpr auto max_count = std::numeric_limits<std::size_t>::max();
    test::throws<std::invalid_argument>([] { RadixPrefixCache c({1, 0, {}, 0}); });
    test::throws<std::invalid_argument>([] { RadixPrefixCache c({0, 1, {}}); });
    test::throws<std::invalid_argument>([&] { RadixPrefixCache c({max_count, 1, temp.path, 1}); });
    test::throws<std::invalid_argument>([&] { RadixPrefixCache c({0, max_count / 2, temp.path, 8}); });
    test::throws<std::ios_base::failure>([&] { RadixPrefixCache c({0, 1, temp.dir}); });
    {
        RadixPrefixCache cache({0, 0, temp.path});
        CHECK(cache.insert({}) == 0);
        CHECK(cache.insert(seq) == 0);
        CHECK(cache.residency({}) == Residency::Evicted);
        CHECK(cache.pin(seq).size() == 0);
        CHECK(cache.promote(seq) == 0);
        CHECK(cache.restore(seq, {}) == Match{0, 0, 5});
        CHECK(cache.match_and_plan_restore({}) == RestorePlan{});
        CHECK(cache.check_invariants());
        CHECK(!std::filesystem::exists(temp.path));
    }
    {
        RadixPrefixCache cache({0, 3, temp.path});
        CHECK(cache.insert(seq) == 3);
        CHECK(cache.match(seq) == Match{0, 3, 2});
        CHECK(cache.promote(seq) == 0);
        std::array<std::byte, 11> short_buf{};
        test::throws<std::invalid_argument>([&] { cache.restore(seq, short_buf); });
        test::throws<std::invalid_argument>([&] { cache.insert(seq, short_buf); });
        test::check_restore(cache, seq);
        CHECK(cache.check_invariants());
    }
    {
        RadixPrefixCache cache({1, 1, temp.path, 1});
        std::array<std::byte, 5> data{};
        test::throws<std::invalid_argument>([&] { cache.insert(seq); });
        CHECK(cache.insert(seq, data) == 2);
        auto pin = cache.pin(seq);
        CHECK(cache.insert(test::Key{6, 7}, std::span(data).first(2)) == 0);
        CHECK(cache.match(seq) == Match{1, 1, 3});
        pin.reset();
        CHECK(cache.insert(test::Key{6, 7}, std::span(data).first(2)) == 2);
        CHECK(cache.match(seq).hits() == 0);
        CHECK(cache.check_invariants());
    }
    {
        RadixPrefixCache cache({3, 0, {}});
        CHECK(cache.insert(seq) == 3);
        CHECK(cache.insert(test::Key{42}) == 1);
        CHECK(cache.match(seq) == Match{2, 0, 3});
        CHECK(cache.stats().evicted_pages == 1);
        CHECK(cache.check_invariants());
    }
}
