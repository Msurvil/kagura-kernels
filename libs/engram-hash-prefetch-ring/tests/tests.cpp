// SPDX-License-Identifier: MIT
#include "engram/engram.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <new>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>

std::size_t allocation_count() noexcept;

namespace {
using namespace engram;

#define CHECK(expression) do { if (!(expression)) { \
    std::cerr << "Check failed on line " << __LINE__ << " (" #expression ")\n"; \
    std::abort(); \
} } while (false)

template<class Exception = std::invalid_argument, class Fn>
void expect_error(Fn fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

void rolling_hash() {
    expect_error([] { RollingHasher bad(0); });
    expect_error([] { RollingHasher bad(9, 6); });
    expect_error([] { RollingHasher bad(9, 4, static_cast<HashBackend>(100)); });
    if (!avx2_available()) {
        expect_error([] { RollingHasher bad(37, 4, HashBackend::avx2); });
    }
    RollingHasher h(10000000019ULL, 8, HashBackend::scalar, 123);
    const std::array<std::int32_t, 5> tokens{91, -1, INT32_MIN, 0, INT32_MAX};
    CHECK(h.hash_window({}).max_order == 0);
    CHECK(h.push(12).max_order == 0);
    CHECK(h.push(-31).max_order == 2);
    CHECK(h.push(98).max_order == 3);
    const auto& f = h.hash_window(tokens);
    CHECK(f.max_order == 4);
    CHECK(f.order(2).hashes[0] == 0xdefe322c264686a7ULL);
    CHECK(f.order(2).rows[0] == 8710662245ULL);
    CHECK(f.order(3).hashes[6] == 0x48ab027b778c4dcbULL);
    CHECK(f.order(3).rows[6] == 2838594014ULL);
    constexpr HeadValues hashes{0x7e3006d6957bf8c2ULL, 0x38393aab11f007abULL,
                                0x8520575f8ea1088aULL, 0x285e2c2d314bdd9bULL,
                                0x6cb267ad33fe34acULL, 0xc18ba4c41f9bf014ULL,
                                0x94a026f13ad4c676ULL, 0x09d29fae71a76dd7ULL};
    constexpr HeadValues rows{4929203304ULL, 2196232482ULL, 5200247400ULL, 1576869595ULL,
                              4245972448ULL, 7560370439ULL, 5805687284ULL, 383701135ULL};
    CHECK(f.order(4).hashes == hashes);
    CHECK(f.order(4).rows == rows);

    RollingHasher stream(10000000019ULL, 8, HashBackend::automatic, 123);
    CHECK(stream.backend() == (avx2_available() ? HashBackend::avx2 : HashBackend::scalar));
    std::array<std::int32_t, 500> sequence{};
    std::mt19937 rng(19);
    for (std::size_t i = 0; i < sequence.size(); ++i) {
        sequence[i] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(rng()));
        const auto& rolling = stream.push(sequence[i]);
        for (std::size_t n = 2; n <= std::min<std::size_t>(i + 1, 4); ++n) {
            const auto& direct = h.hash_window(std::span{sequence}.subspan(i + 1 - n, n));
            CHECK(rolling.order(n).hashes == direct.order(n).hashes);
            CHECK(rolling.order(n).rows == direct.order(n).rows);
        }
    }
    stream.reset();
    CHECK(stream.push(0).max_order == 0);
}

void simd_identity() {
    std::mt19937_64 rng(4321);
    constexpr std::array<std::uint64_t, 5> sizes{1, 31, 4096, 0x123456781234ULL, UINT64_MAX};
    for (const auto heads : {4U, 8U}) {
        for (const auto rows : sizes) {
            const auto seed = rng();
            RollingHasher scalar(rows, heads, HashBackend::scalar, seed);
            RollingHasher simd(rows, heads, HashBackend::avx2, seed);
            CHECK(simd.backend() == HashBackend::avx2);
            for (std::size_t i = 0; i < 10000; ++i) {
                if (i % 239 == 0) {
                    scalar.reset();
                    simd.reset();
                }
                const auto token = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(rng()));
                const auto& a = scalar.push(token);
                const auto& b = simd.push(token);
                CHECK(a.max_order == b.max_order);
                for (std::size_t n = 2; n <= a.max_order; ++n) {
                    CHECK(a.order(n).hashes == b.order(n).hashes);
                    CHECK(a.order(n).rows == b.order(n).rows);
                    for (std::size_t j = 0; j < heads; ++j) {
                        CHECK(b.order(n).rows[j] < rows);
                    }
                }
            }
        }
    }
}

void hash_quality() {
    constexpr unsigned samples = 32768;
    constexpr std::size_t buckets = 256;
    RollingHasher h(buckets, 8), changed(buckets, 8);
    std::mt19937 rng(782);
    double worst_bias = 0, max_chi = 0;
    for (std::size_t n = 2; n <= 4; ++n) {
        std::array<std::array<unsigned, buckets>, 8> counts{};
        HeadValues flipped{}, separation{};
        for (unsigned i = 0; i < samples; ++i) {
            std::array<std::int32_t, 4> window{};
            for (auto& token : window) {
                token = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(rng()));
            }
            const auto& a = h.hash_window(window).order(n);
            window[3 - (i / 32) % n] ^= std::bit_cast<std::int32_t>(std::uint32_t{1} << (i % 32));
            const auto& b = changed.hash_window(window).order(n);
            for (std::size_t j = 0; j < 8; ++j) {
                ++counts[j][a.rows[j]];
                flipped[j] += std::popcount(a.hashes[j] ^ b.hashes[j]);
                separation[j] += std::popcount(a.hashes[j] ^ a.hashes[(j + 1) % 8]);
            }
        }
        constexpr double expected = static_cast<double>(samples) / buckets;
        for (std::size_t j = 0; j < 8; ++j) {
            double chi = 0;
            for (auto count : counts[j]) {
                chi += (count - expected) * (count - expected) / expected;
            }
            CHECK(chi > 130 && chi < 400);
            max_chi = std::max(max_chi, chi);
            for (auto total : {flipped[j], separation[j]}) {
                const auto bias = std::abs(static_cast<double>(total) / (samples * 64) - 0.5);
                CHECK(bias < 0.01);
                worst_bias = std::max(worst_bias, bias);
            }
        }
    }
    std::cout << "Max bit bias " << worst_bias << ", max chi-squared " << max_chi << '\n';
}

auto payload(const std::uint64_t& value) {
    return std::as_bytes(std::span{&value, 1});
}

std::uint64_t unpack(std::span<const std::byte> bytes) {
    std::uint64_t value;
    CHECK(bytes.size() == sizeof(value));
    std::memcpy(&value, bytes.data(), sizeof(value));
    return value;
}

void cache_lru() {
    expect_error([] { HotRowCache bad(0, 1); });
    expect_error([] { HotRowCache bad(1, 0); });
    expect_error<std::length_error>([] { HotRowCache bad(2, SIZE_MAX); });
    HotRowCache cache(3, 8);
    CHECK(cache.get(0).empty());
    CHECK(cache.put(0, payload(10)));
    CHECK(cache.put(UINT64_MAX, payload(20)));
    CHECK(cache.put(4, payload(30)));
    CHECK(unpack(cache.get(0)) == 10);
    CHECK(cache.put(5, payload(40)));
    CHECK(cache.get(UINT64_MAX).empty());
    CHECK(cache.put(4, payload(31)));
    CHECK(!cache.put(0, {}));
    CHECK(cache.put(6, payload(50)));
    CHECK(cache.get(0).empty());
    CHECK(unpack(cache.get(4)) == 31);
    CHECK(unpack(cache.get(5)) == 40);
    CHECK(cache.size() == cache.capacity());
    const auto stats = cache.stats();
    CHECK(stats.hits == 3 && stats.misses == 3 && stats.evictions == 2);

    HotRowCache single(1, 8);
    CHECK(single.put(1, payload(51)));
    CHECK(single.put(2, single.get(1)));
    CHECK(unpack(single.get(2)) == 51);
    CHECK(single.get(1).empty());
    CHECK(single.stats().evictions == 1);
}

// Mirrored halves with ten low zero bits all map to slot 0 for this cache.
std::uint64_t collision(std::uint64_t i) {
    const auto x = (i & 0x3fffff) << 10;
    return (x << 32) | x;
}

void cache_collisions() {
    constexpr std::size_t capacity = 97;
    HotRowCache cache(capacity, 8);
    std::map<std::uint64_t, std::uint64_t> age_to_key;
    struct Record { std::uint64_t age, value; };
    std::map<std::uint64_t, Record> records;
    CacheStats expected;
    std::mt19937_64 rng(976);
    for (std::uint64_t clock = 0; clock < 50000; ++clock) {
        const auto key = clock < 10000 || rng() % 3 != 0
                             ? collision((rng() % 197) * 2239231)
                             : rng() % 100;
        const bool write = rng() % 2 == 0;
        auto it = records.find(key);
        if (!write) {
            const auto result = cache.get(key);
            if (it == records.end()) {
                ++expected.misses;
                CHECK(result.empty());
                continue;
            }
            ++expected.hits;
            CHECK(unpack(result) == it->second.value);
        } else {
            CHECK(cache.put(key, payload(clock)));
        }
        if (it != records.end()) {
            age_to_key.erase(it->second.age);
        } else if (records.size() == capacity) {
            ++expected.evictions;
            records.erase(age_to_key.begin()->second);
            age_to_key.erase(age_to_key.begin());
        }
        age_to_key[clock] = key;
        records[key] = {clock, write ? clock : it->second.value};
        CHECK(cache.size() == records.size());
    }
    const auto actual = cache.stats();
    CHECK(actual.hits == expected.hits && actual.misses == expected.misses);
    CHECK(actual.evictions == expected.evictions);
    for (const auto& [key, record] : records) {
        CHECK(unpack(cache.get(key)) == record.value);
    }
}

void planner_reconstruction() {
    constexpr std::size_t table_rows = 307;
    constexpr std::size_t base = 123;
    constexpr std::size_t max_io = 16384;
    std::mt19937_64 rng(9912);
    for (const auto width : {1U, 256U, 1253U, 4096U, 6307U}) {
        std::vector<std::byte> table(base + width * table_rows + 4096);
        for (auto& b : table) {
            b = static_cast<std::byte>(rng() & 255);
        }
        std::array<std::uint64_t, 200> rows{};
        ReadPlanner planner(rows.size(), width, 1638, max_io, base);
        for (int round = 0; round < 15; ++round) {
            for (auto& row : rows) {
                row = rng() % table_rows;
            }
            rows[0] = rows[2] = table_rows - 1;
            rows[1] = 0;
            CHECK(planner.plan(rows) == PlanStatus::ok);
            CHECK(planner.scatter().size() == rows.size());

            std::vector<std::vector<std::byte>> buffers;
            std::uint64_t previous = 0;
            for (const auto [offset, bytes] : planner.segments()) {
                CHECK(offset % 4096 == 0 && bytes % 4096 == 0);
                CHECK(bytes > 0 && bytes <= max_io && offset + bytes <= table.size());
                CHECK(buffers.empty() || previous < offset);
                previous = offset;
                buffers.emplace_back(table.data() + offset, table.data() + offset + bytes);
            }
            std::map<std::uint64_t, std::size_t> first;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                first.try_emplace(rows[i], i);
                const auto [segment, within, size] = planner.scatter()[i];
                CHECK(segment < buffers.size() && within + size <= buffers[segment].size());
                CHECK(size == width);
                CHECK(planner.segments()[segment].offset + within == base + rows[i] * width);
                CHECK(std::memcmp(buffers[segment].data() + within,
                                  table.data() + base + rows[i] * width, size) == 0);
                const auto& original = planner.scatter()[first.at(rows[i])];
                CHECK(original.segment_idx == segment && original.offset_in_seg == within);
            }
            CHECK(first.size() == planner.unique_indices().size());
            std::size_t pos = 0;
            for (const auto& pair : first) {
                CHECK(planner.unique_indices()[pos++] == pair.second);
            }
        }
    }
}

void planner_limits() {
    expect_error([] { ReadPlanner bad(1, 0); });
    expect_error([] { ReadPlanner bad(0, 1); });
    expect_error([] { ReadPlanner bad(1, 1, 0, 4095); });
    ReadPlanner planner(6, 1024, 1024, 8192);
    const std::array<std::uint64_t, 6> rows{8, 5, 3, 0, 3, 9};
    CHECK(planner.plan(rows) == PlanStatus::ok);
    CHECK(planner.segments().size() == 2 && planner.unique_indices().size() == 5);
    CHECK(planner.segments()[0].offset == 0 && planner.segments()[0].bytes == 8192);
    CHECK(planner.segments()[1].offset == 8192 && planner.segments()[1].bytes == 4096);
    CHECK(planner.scatter()[2].offset_in_seg == 3072);
    ReadPlanner narrow(6, 1024, 1023, 16384);
    CHECK(narrow.plan(rows) == PlanStatus::ok);
    CHECK(narrow.segments().size() == 3);
    CHECK(planner.plan({}) == PlanStatus::ok && planner.segments().empty());

    ReadPlanner cap(3, 4096, 8192, 9000);
    CHECK(cap.plan(std::array<std::uint64_t, 3>{2, 0, 1}) == PlanStatus::ok);
    CHECK(cap.segments().size() == 2 && cap.segments()[0].bytes == 8192);
    CHECK(cap.plan(rows) == PlanStatus::too_many_rows);
    CHECK(cap.segments().empty() && cap.scatter().empty() && cap.unique_indices().empty());

    ReadPlanner straddle(2, 3000, 0, 4096);
    CHECK(straddle.plan(std::array<std::uint64_t, 2>{0, 1}) == PlanStatus::row_too_large);
    CHECK(straddle.segments().empty() && straddle.scatter().empty());
    const std::array<std::uint64_t, 1> overflow{UINT64_MAX};
    CHECK(planner.plan(overflow) == PlanStatus::offset_overflow);
    ReadPlanner high_base(1, 1, 0, 4096, UINT64_MAX - 1);
    CHECK(high_base.plan(std::array<std::uint64_t, 1>{0}) == PlanStatus::offset_overflow);
    ReadPlanner large(4, 1);
    const std::array<std::uint64_t, 4> sparse{UINT64_MAX - 4096, 0, 1ULL << 55, 1ULL << 44};
    CHECK(large.plan(sparse) == PlanStatus::ok);
    CHECK(large.segments().size() == 4);
    CHECK(large.segments()[3].offset == UINT64_MAX - 8191);
    CHECK(large.scatter()[0].offset_in_seg == 4095);
    CHECK(large.scatter()[2].segment_idx == 2);
}

void ring_cancellation() {
    expect_error([] { PrefetchRing bad(0); });
    PrefetchRing ring(16);
    const auto fill = [](std::span<std::byte> bytes) {
        std::fill(bytes.begin(), bytes.end(), std::byte{42});
        return true;
    };
    const auto check = [](std::span<const std::byte> bytes) {
        CHECK(bytes.front() == std::byte{42} && bytes.back() == std::byte{42});
    };
    CHECK(!ring.try_consume(0, check));
    CHECK(ring.try_prefetch(0, fill) == PrefetchResult::published);
    CHECK(ring.try_prefetch(1, fill) == PrefetchResult::published);
    CHECK(ring.try_prefetch(2, fill) == PrefetchResult::busy);
    CHECK(!ring.try_consume(2, check));
    ring.cancel_before(2);
    ring.cancel_before(1);
    CHECK(!ring.try_consume(1, check));
    CHECK(ring.try_prefetch(1, fill) == PrefetchResult::cancelled);
    CHECK(ring.try_prefetch(2, [](auto) { return false; }) == PrefetchResult::failed);
    CHECK(!ring.try_consume(2, check));
    CHECK(ring.try_prefetch(2, fill) == PrefetchResult::published);
    expect_error<std::runtime_error>([&] {
        (void)ring.try_consume(2, [](auto) { throw std::runtime_error("test"); });
    });

    std::atomic<bool> started{false};
    std::thread worker([&] {
        const auto result = ring.try_prefetch(3, [&](auto bytes) {
            started.store(true, std::memory_order_release);
            while (!ring.cancelled(3)) {
                std::this_thread::yield();
            }
            return fill(bytes);
        });
        CHECK(result == PrefetchResult::cancelled);
    });
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    ring.cancel_before(4);
    worker.join();
    CHECK(!ring.try_consume(3, check));
    CHECK(ring.try_prefetch(4, fill) == PrefetchResult::published);
    CHECK(ring.try_prefetch(5, fill) == PrefetchResult::published);
    CHECK(ring.try_consume(4, check));
    CHECK(ring.try_consume(5, check));
    CHECK(!ring.try_consume(5, check));

    // Cancelling the active step must not hand a borrowed buffer to the writer.
    CHECK(ring.try_prefetch(6, fill) == PrefetchResult::published);
    std::atomic<bool> tried{false};
    std::thread retry([&] {
        while (!ring.cancelled(6)) {
            std::this_thread::yield();
        }
        CHECK(ring.try_prefetch(8, fill) == PrefetchResult::busy);
        tried.store(true, std::memory_order_release);
    });
    CHECK(ring.try_consume(6, [&](auto bytes) {
        ring.cancel_before(8);
        while (!tried.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        check(bytes);
    }));
    retry.join();
    CHECK(ring.try_prefetch(8, fill) == PrefetchResult::published);
    CHECK(ring.try_consume(8, check));
    CHECK(ring.try_prefetch(PrefetchRing::max_step, fill) == PrefetchResult::published);
    CHECK(ring.try_consume(PrefetchRing::max_step, check));
    CHECK(ring.try_prefetch(UINT64_MAX, fill) == PrefetchResult::failed);
    CHECK(!ring.try_consume(UINT64_MAX, check));
}

void ring_stress() {
    using Block = std::array<std::uint64_t, 32>;
    constexpr std::uint64_t steps = 100000;
    PrefetchRing ring(sizeof(Block));
    auto word = [](std::uint64_t step, std::size_t i) {
        return (step * 0xe064fbe73d68ab35ULL) ^ (i * 0x9e3779b97f4a7c15ULL);
    };
    std::uint64_t produced = 0, consumed = 0;
    std::thread worker([&] {
        for (std::uint64_t step = 0; step < steps; ++step) {
            for (;;) {
                const auto result = ring.try_prefetch(step, [&](auto bytes) {
                    Block block{};
                    for (std::size_t i = 0; i < block.size(); ++i) {
                        block[i] = word(step, i);
                        produced += block[i];
                    }
                    std::memcpy(bytes.data(), block.data(), sizeof(block));
                    return true;
                });
                if (result == PrefetchResult::published) {
                    break;
                }
                CHECK(result == PrefetchResult::busy);
                std::this_thread::yield();
            }
        }
    });
    for (std::uint64_t step = 0; step < steps; ++step) {
        while (!ring.try_consume(step, [&](auto bytes) {
            Block block{};
            if (step % 263 == 0) {
                std::this_thread::yield();
            }
            std::memcpy(block.data(), bytes.data(), sizeof(block));
            for (std::size_t i = 0; i < block.size(); ++i) {
                CHECK(block[i] == word(step, i));
                consumed += block[i];
            }
        })) {
            std::this_thread::yield();
        }
    }
    worker.join();
    CHECK(consumed == produced);
    std::cout << steps << " steps verified, checksum " << consumed << '\n';
}

void no_allocations() {
    const auto initial = allocation_count();
    ::operator delete(::operator new(1));
    CHECK(allocation_count() == initial + 1);
    HotRowCache cache(64, 8);
    PrefetchRing ring(8);
    ReadPlanner planner(24, 96, 2048, 16384);
    std::array<std::uint64_t, 24> rows{};
    RollingHasher h(1ULL << 50, 8), scalar(1ULL << 50, 8, HashBackend::scalar);
    const auto before = allocation_count();
    for (std::uint64_t step = 0; step < 10000; ++step) {
        const auto token = static_cast<std::int32_t>(step);
        const auto& frame = h.push(token);
        const auto& other = scalar.push(token);
        std::size_t count = 0;
        for (std::size_t n = 2; n <= frame.max_order; ++n) {
            CHECK(frame.order(n).hashes == other.order(n).hashes);
            for (const auto row : frame.order(n).rows) {
                rows[count++] = row;
            }
        }
        CHECK(planner.plan(std::span{rows}.first(count)) == PlanStatus::ok);
        const auto key = collision(step);
        CHECK(cache.get(key).empty());
        CHECK(cache.put(key, payload(step)));
        CHECK(ring.try_prefetch(step, [&](auto buffer) {
            const auto row = cache.get(key);
            std::memcpy(buffer.data(), row.data(), row.size());
            return true;
        }) == PrefetchResult::published);
        if (step % 7 == 0) {
            ring.cancel_before(step + 1);
        } else {
            CHECK(ring.try_consume(step, [&](auto bytes) { CHECK(unpack(bytes) == step); }));
        }
    }
    const auto after = allocation_count();
    CHECK(after == before);
    std::cout << "Hot-path operator new calls " << after - before << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name{argv[1]};
    if (name == "simd_identity" && !avx2_available()) {
        std::cout << "AVX2 unavailable\n";
        return 77;
    }
    constexpr struct Test { std::string_view name; void (*run)(); } tests[] = {
        {"rolling_hash", rolling_hash}, {"simd_identity", simd_identity},
        {"hash_quality", hash_quality}, {"cache_lru", cache_lru},
        {"cache_collisions", cache_collisions}, {"planner_reconstruction", planner_reconstruction},
        {"planner_limits", planner_limits}, {"ring_cancellation", ring_cancellation},
        {"ring_stress", ring_stress}, {"no_allocations", no_allocations}
    };
    for (const auto& test : tests) {
        if (name == test.name) {
            test.run();
            return 0;
        }
    }
    return 2;
}
