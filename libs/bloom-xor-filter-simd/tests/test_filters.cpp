// SPDX-License-Identifier: MIT
#include "bloom_xor_filter_simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {

using Bloom = bxf::BlockedBloomFilter;
using Backend = Bloom::Backend;
using Key = std::uint64_t;
constexpr std::size_t key_count = 100'000;
constexpr std::size_t probes = 500'000;

#define CHECK(expression) do { if (!(expression)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expression); \
    throw std::runtime_error("check failed"); \
} } while (false)

template<class Exception, class F>
void expect_throw(F&& f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception was not thrown");
}

std::vector<Key> make_keys() {
    std::vector<Key> keys(key_count);
    std::iota(keys.begin(), keys.end(), Key{0});
    return keys;
}

template<class Filter>
void verify_membership(const Filter& filter, double probability) {
    for (Key key = 0; key < key_count; ++key) {
        CHECK(filter.contains(key));
    }
    std::size_t hits = 0;
    for (Key key = key_count; key < key_count + probes; ++key) {
        hits += filter.contains(key);
    }
    const double expected = probes * probability;
    const double sigma = std::sqrt(expected * (1.0 - probability));
    std::printf("0 misses / %zu inserted, %zu false positives / %zu unseen "
                "(%.5f%%, model %.5f%%)\n", key_count, hits, probes,
                100.0 * static_cast<double>(hits) / probes, 100.0 * probability);
    CHECK(hits > 0);
    CHECK(std::abs(static_cast<double>(hits) - expected) <= 6.0 * sigma + 1.0);
}

double blocked_probability(std::size_t lines) {
    // Average the conditional eight-lane FPR over Binomial(key_count, 1/lines).
    const double p = 1.0 / static_cast<double>(lines);
    double weight = std::exp(key_count * std::log1p(-p));
    double result = 0;
    for (std::size_t n = 0; n <= key_count && weight > 0; ++n) {
        const double occupied = 1.0 - std::pow(63.0 / 64.0, static_cast<double>(n));
        result += weight * std::pow(occupied, 8);
        weight *= static_cast<double>(key_count - n) / static_cast<double>(n + 1) * p / (1.0 - p);
    }
    return result;
}

void bloom_test() {
    Bloom automatic(key_count);
    CHECK(automatic.backend() == (Bloom::avx2_available() ? Backend::AVX2 : Backend::Scalar));
    CHECK(automatic.payload_bytes() == ((key_count * 12 + 511) / 512) * 64);
    const auto* storage = automatic.bytes().data();
    CHECK(reinterpret_cast<std::uintptr_t>(storage) % 64 == 0);
    CHECK(!automatic.contains(0));
    automatic.insert(0);
    automatic.insert(0);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < automatic.payload_bytes(); i += 64) {
        const auto line = automatic.bytes().subspan(i, 64);
        int ones = 0;
        for (const auto byte : line) {
            ones += std::popcount(std::to_integer<unsigned>(byte));
        }
        if (ones != 0) {
            CHECK(ones == 8);
            ++changed;
        }
    }
    CHECK(changed == 1);
    for (Key key = 1; key < key_count; ++key) {
        automatic.insert(key);
    }
    verify_membership(automatic, blocked_probability(automatic.payload_bytes() / 64));
    CHECK(automatic.bytes().data() == storage);

    Bloom small(0, Backend::Scalar);
    CHECK(small.payload_bytes() == 64);
    small.insert(UINT64_MAX);
    CHECK(small.contains(UINT64_MAX));
    CHECK(Bloom(513, Backend::Scalar, 1).payload_bytes() == 128);
    expect_throw<std::invalid_argument>([] { Bloom bad(1, Backend::Scalar, 0); });
    expect_throw<std::length_error>([] { Bloom bad((std::numeric_limits<std::size_t>::max)()); });
    if (!Bloom::avx2_available()) {
        expect_throw<std::invalid_argument>([] { Bloom bad(1, Backend::AVX2); });
    }
}

int parity_test() {
    if (!Bloom::avx2_available()) {
        std::puts("AVX2 unavailable in this build or CPU");
        return 77;
    }
    Bloom scalar(key_count, Backend::Scalar);
    Bloom simd(key_count, Backend::AVX2);
    CHECK(scalar.backend() == Backend::Scalar);
    CHECK(simd.backend() == Backend::AVX2);
    for (Key key = 0; key < key_count; ++key) {
        scalar.insert(key);
        simd.insert(key);
        if (std::has_single_bit(key + 1)) {
            CHECK(std::ranges::equal(scalar.bytes(), simd.bytes()));
        }
    }
    CHECK(std::ranges::equal(scalar.bytes(), simd.bytes()));
    for (Key key = 0; key < key_count + probes; ++key) {
        CHECK(scalar.contains(key) == simd.contains(key));
        if (key < key_count) {
            CHECK(scalar.contains(key));
        }
    }
    return 0;
}

template<class Filter, unsigned Bits>
void xor_test() {
    const auto keys = make_keys();
    const Filter filter(keys);
    CHECK(filter.size() == key_count);
    const auto slots = filter.payload_bytes() / (Bits / 8);
    CHECK(slots >= 123'000 && slots <= 123'035);
    verify_membership(filter, 1.0 / (1U << Bits));
}

template<class Filter>
void edge_test() {
    const Filter empty(std::span<const Key>{});
    CHECK(empty.empty() && empty.size() == 0 && empty.payload_bytes() == 0);
    CHECK(!empty.contains(0)); // Both hash and fingerprint are zero.
    CHECK(!Filter::deserialize(empty.serialize()).contains(UINT64_MAX));

    constexpr std::array<Key, 1> one{UINT64_MAX};
    const Filter single(one);
    CHECK(single.size() == 1 && single.contains(one[0]));
    CHECK(Filter(std::vector<Key>(2048, one[0])).serialize() == single.serialize());

    // The first seed maps both keys to vertices (10, 12, 29). Seed two peels.
    constexpr std::array<Key, 2> pair{0, 3223};
    constexpr std::array<Key, 5> repeated{3223, 0, 3223, 3223, 0};
    Filter retried(pair);
    CHECK(retried.size() == 2 && retried.contains(0) && retried.contains(3223));
    const auto snapshot = retried.serialize();
    CHECK(snapshot[16] == std::byte{0x2a}); // Low byte of the second seed.
    CHECK(Filter(repeated).serialize() == snapshot);
    Filter moved(std::move(retried));
    CHECK(retried.empty());
    CHECK(moved.serialize() == snapshot);
    retried = moved;
    CHECK(retried.serialize() == snapshot);
}

template<class Filter, class WrongWidth>
void serialization_test() {
    const auto keys = make_keys();
    const Filter original(keys);
    const auto bytes = original.serialize();
    CHECK(bytes.size() == original.payload_bytes() + 32);
    const auto copy = Filter::deserialize(bytes);
    CHECK(copy.size() == key_count);
    CHECK(copy.serialize() == bytes);
    for (Key key = 0; key < key_count + probes; ++key) {
        CHECK(original.contains(key) == copy.contains(key));
    }
    expect_throw<std::invalid_argument>([&] { (void)WrongWidth::deserialize(bytes); });
    const auto reject = [](std::span<const std::byte> input) {
        expect_throw<std::invalid_argument>([&] { (void)Filter::deserialize(input); });
    };
    for (std::size_t n = 0; n <= 32; ++n) {
        reject(std::span{bytes}.first(n));
    }
    reject(std::span{bytes}.first(bytes.size() - 1));
    auto damaged = bytes;
    for (std::size_t offset = 0; offset <= 28; ++offset) {
        damaged[offset] ^= std::byte{0xff};
        reject(damaged);
        damaged[offset] ^= std::byte{0xff};
    }
    damaged.back() ^= std::byte{1};
    reject(damaged);
    damaged = bytes;
    damaged.push_back(std::byte{0});
    reject(damaged);
}

} // namespace

int main(int argc, char** argv) try {
    using bxf::XorFilter8;
    using bxf::XorFilter16;
    const std::string_view suite = argc == 2 ? argv[1] : "";
    if (suite == "bloom") {
        bloom_test();
    } else if (suite == "parity") {
        return parity_test();
    } else if (suite == "xor8") {
        xor_test<XorFilter8, 8>();
    } else if (suite == "xor16") {
        xor_test<XorFilter16, 16>();
    } else if (suite == "edges") {
        edge_test<XorFilter8>();
        edge_test<XorFilter16>();
    } else if (suite == "serialization") {
        serialization_test<XorFilter8, XorFilter16>();
        serialization_test<XorFilter16, XorFilter8>();
    } else {
        throw std::invalid_argument("unknown suite");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
