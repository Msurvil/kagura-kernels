#include "support.hpp"

#include <limits>

using namespace ngram;

int main() {
    for (const auto policy : {Policy::lfu, Policy::w_tinylfu}) {
        for (const auto width : {1u, 63u, 64u, 65u, 2048u, 8192u}) {
            for (const auto n : {1u, 2u, 3u, 32u, 33u, 64u, 65u}) {
                auto config = test::exact(n, width, policy, 4);
                HotRowCache cache(config);
                CHECK(cache.capacity() == 4 * n);
                CHECK(cache.memory_bytes() == config.budget_bytes);
                CHECK(cache.row_bytes() == width);
                CHECK(cache.memory_bytes() > cache.capacity() * width);
                --config.budget_bytes;
                if (n == 1) {
                    test::throws<std::invalid_argument>([&] { HotRowCache rejected(config); });
                } else {
                    HotRowCache previous(config);
                    CHECK(previous.capacity() == 4 * (n - 1));
                    CHECK(previous.memory_bytes() <= config.budget_bytes);
                }
            }
        }
        HotRowCache single(test::exact(1, 16, policy));
        test::put(single, 1);
        auto pin = single.lookup(1);
        CHECK(single.insert(2, test::row<16>(2)) == InsertResult::busy);
        CHECK(test::matches(pin, test::row<16>(1)));
        CHECK(!single.lookup(2));
        pin.reset();
        test::put(single, 2);
        CHECK(!single.lookup(1));
        CHECK(test::matches(single.lookup(2), test::row<16>(2)));

        // Size the 2 GiB example without faulting its pages into RAM.
        Config large{std::size_t{2} << 30, 4096, 32, policy};
        CHECK(HotRowCache::required_bytes(large, 16000) <= large.budget_bytes);
        CHECK(HotRowCache::required_bytes(large, 16384) > large.budget_bytes);
    }
    for (auto count : {0u, 3u, 512u}) {
        test::throws<std::invalid_argument>([&] { HotRowCache bad({8192, 16, count}); });
    }
    test::throws<std::invalid_argument>([] { HotRowCache bad({8192, 0, 1}); });
    test::throws<std::invalid_argument>([] {
        HotRowCache bad({8192, 1, 1, static_cast<Policy>(44)});
    });
    test::throws<std::invalid_argument>([] {
        (void)HotRowCache::required_bytes({0, 64}, 0);
    });
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    test::throws<std::length_error>([] { HotRowCache bad({limit, limit, 1}); });
    test::throws<std::length_error>([] {
        (void)HotRowCache::required_bytes({0, 64}, limit);
    });
    test::throws<std::length_error>([] {
        (void)HotRowCache::required_bytes({0, limit / 8}, 100);
    });
}
