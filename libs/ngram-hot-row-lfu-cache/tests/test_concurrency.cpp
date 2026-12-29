#include "support.hpp"

#include <atomic>
#include <random>
#include <thread>
#include <vector>

using namespace ngram;

namespace {
void pinned_writer(Policy policy) {
    HotRowCache cache(test::exact(1, 8192, policy));
    const auto old_bytes = test::row<8192>(0x123456789abcdef0ULL);
    const auto new_bytes = test::row<8192>(0xfedcba9876543210ULL);
    CHECK(cache.insert(10, old_bytes) == InsertResult::inserted);
    auto held = cache.lookup(10);
    std::atomic<bool> attempted{false};
    std::atomic<bool> released{false};
    std::thread writer([&] {
        CHECK(cache.insert(10, new_bytes) == InsertResult::busy);
        CHECK(cache.insert(11, new_bytes) == InsertResult::busy);
        attempted.store(true);
        while (!released.load()) std::this_thread::yield();
        CHECK(cache.insert(10, new_bytes) == InsertResult::updated);
        CHECK(test::matches(cache.lookup(10), new_bytes));
        CHECK(cache.insert(11, new_bytes) == InsertResult::inserted);
    });
    while (!attempted.load()) std::this_thread::yield();
    CHECK(test::matches(held, old_bytes));
    held.reset();
    released.store(true);
    writer.join();
    CHECK(!cache.lookup(10));
    CHECK(test::matches(cache.lookup(11), new_bytes));
}

void stress(Policy policy) {
    constexpr auto width = 2048;
    constexpr auto count = 1024;
    HotRowCache cache(test::exact(4, width, policy, 32, 31));
    std::vector<std::array<std::byte, width>> backing(count);
    for (RowId id = 0; id < count; ++id) {
        backing[id] = test::row<width>(id);
        CHECK(cache.insert(id, backing[id]) == InsertResult::inserted);
    }
    constexpr unsigned readers = 4;
    constexpr unsigned writers = 2;
    std::atomic<unsigned> ready{0};
    std::atomic<unsigned> checked{0};
    std::atomic<unsigned> inserted{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < readers + writers; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937_64 rng(2026 + t);
            ++ready;
            while (ready.load() != readers + writers) std::this_thread::yield();
            if (t < readers) {
                std::array<RowId, 32> ids{};
                std::array<RowView, 32> views;
                std::array<std::size_t, 32> misses{};
                unsigned local = 0;
                for (unsigned round = 0; round < 3000; ++round) {
                    for (auto& id : ids) id = rng() % count;
                    const auto n = cache.lookup_batch(ids, views, misses);
                    if (round % 8 == 0) std::this_thread::yield();
                    for (std::size_t i = 0; i < n; ++i) CHECK(!views[misses[i]]);
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        if (views[i]) {
                            CHECK(test::matches(views[i], backing[ids[i]]));
                            ++local;
                        }
                    }
                }
                checked += local;
            } else {
                unsigned local = 0;
                for (unsigned i = 0; i < 60000; ++i) {
                    const auto id = rng() % count;
                    if (cache.insert(id, backing[id]) == InsertResult::inserted) ++local;
                }
                inserted += local;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    CHECK(checked > 10000);
    CHECK(inserted > 10000);
}
} // namespace

int main() {
    for (auto policy : {Policy::lfu, Policy::w_tinylfu}) {
        pinned_writer(policy);
        stress(policy);
    }
}
