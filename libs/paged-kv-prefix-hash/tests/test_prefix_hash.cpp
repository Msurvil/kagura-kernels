// SPDX-License-Identifier: MIT
#include <paged_kv/prefix_hash.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace {
using namespace paged_kv;
using Page = std::array<Token, 16>;
using Tokens = std::span<const Token>;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #__VA_ARGS__); \
    std::exit(EXIT_FAILURE); \
} } while (false)

template<class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    CHECK(false);
}

void vectors() {
    static_assert(sizeof(BlockHash128) == 16);
    for (const auto backend : {Backend::Scalar, Backend::Auto, Backend::AVX2}) {
        const BlockHasher hasher(backend);
        const auto expected = backend == Backend::Scalar || !avx2_available()
            ? Backend::Scalar : Backend::AVX2;
        CHECK(hasher.backend() == expected);
        std::array<Token, 64> data{};
        auto p = hasher.hash({}, Tokens(data).first(16));
        CHECK(p == BlockHash128{0x6c4cfa7fcb6061c2ULL, 0x5a707a74e273cb94ULL});
        std::iota(data.begin(), data.end(), 0U);
        p = hasher.hash(p, Tokens(data).first(32), 0x0123456789abcdefULL);
        CHECK(p == BlockHash128{0x3604896f9c71653dULL, 0xb4c20b318bf16536ULL});
        for (auto& v : data) v = (v + 1) * 0x914f8ba7U;
        p = hasher.hash(p, data, UINT64_MAX);
        CHECK(p == BlockHash128{0x5a2b00cae529e9e4ULL, 0x230e0c915cbe515cULL});
        rejects([&] { (void)hasher.hash({}, Tokens(data).first(15)); });
        rejects([&] { (void)hasher.hash({}, {}); });
    }
    rejects([] { PrefixHashIndex index(0, 16); });
    rejects([] { PrefixHashIndex index(1, 48); });
    PrefixHashIndex index(1, 32);
    Page data{};
    const auto bad = index.make_key({}, data);
    CHECK(index.insert(bad, 1).status == InsertStatus::InvalidKey);
    CHECK(!index.lookup(bad) && !index.release(bad) && index.size() == 0);
}

void sensitivity() {
    BlockHasher hasher;
    std::array<Token, 64> data{};
    std::iota(data.begin(), data.end(), 0U);
    for (const std::size_t n : {16U, 32U, 64U}) {
        const auto page = Tokens(data).first(n);
        const auto parent = hasher.hash({}, page);
        const auto reference = hasher.hash(parent, page);
        CHECK(reference != parent);
        for (int i = 0; i < 64; ++i) {
            const auto bit = std::uint64_t{1} << i;
            CHECK(reference != hasher.hash({parent.lo ^ bit, parent.hi}, page));
            CHECK(reference != hasher.hash({parent.lo, parent.hi ^ bit}, page));
            CHECK(reference != hasher.hash(parent, page, bit));
        }
        data[0] ^= 1U;
        const auto other = hasher.hash({}, page);
        data[0] ^= 1U;
        CHECK(reference != hasher.hash(other, page));
        CHECK(reference != hasher.hash(hasher.hash({}, page, 42), page));
    }
}

void avalanche() {
    // Transpose flip masks into bit sets. Pairwise XOR counts check whether
    // changing one input bit tends to flip any two output bits together.
    constexpr std::size_t trials = 16384;
    std::mt19937_64 rng(18271);
    BlockHasher hasher(Backend::Scalar);
    for (const std::size_t n : {16U, 32U, 64U}) {
        std::array<std::array<std::uint64_t, trials / 64>, 128> flips{};
        std::array<Token, 64> data;
        const auto page = Tokens(data).first(n);
        for (std::size_t t = 0; t < trials; ++t) {
            for (auto& token : data) token = static_cast<Token>(rng());
            const BlockHash128 parent{rng(), rng()};
            const auto first = hasher.hash(parent, page);
            const auto bit = t % (n * 32);
            data[bit / 32] ^= Token{1} << (bit % 32);
            const auto second = hasher.hash(parent, page);
            CHECK(first != second);
            for (std::size_t i = 0; i < 128; ++i) {
                const auto diff = i < 64 ? first.lo ^ second.lo : first.hi ^ second.hi;
                flips[i][t / 64] |= ((diff >> (i % 64)) & 1U) << (t % 64);
            }
        }
        double worst_bit = 0, worst_pair = 0;
        for (std::size_t i = 0; i < 128; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                int count = 0;
                for (std::size_t k = 0; k < trials / 64; ++k) {
                    count += std::popcount(flips[i][k] ^ (i == j ? 0 : flips[j][k]));
                }
                auto& worst = i == j ? worst_bit : worst_pair;
                worst = std::max(worst, std::abs(double(count) / trials - 0.5));
            }
        }
        std::printf("%zu tokens: worst flip bias %.4f, pair XOR bias %.4f\n",
                    n, worst_bit, worst_pair);
        CHECK(worst_bit < 0.03 && worst_pair < 0.03);
    }
}

void avx2() {
    if (!avx2_available()) std::exit(77);
    BlockHasher scalar(Backend::Scalar), vector(Backend::AVX2);
    CHECK(vector.backend() == Backend::AVX2);
    std::mt19937_64 rng(933);
    std::array<Token, 71> data{};
    for (const std::size_t n : {16U, 32U, 64U}) {
        BlockHash128 parent{};
        for (std::size_t i = 0; i < 4096; ++i) {
            for (auto& token : data) token = static_cast<Token>(rng());
            const auto page = Tokens(data).subspan(i % 8, n);
            const auto salt = rng();
            const auto a = scalar.hash(parent, page, salt);
            const auto b = vector.hash(parent, page, salt);
            CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
            parent = a;
        }
    }
}

struct Pages {
    std::array<Page, 8> data{};
    mutable unsigned calls = 0;

    static bool verify(const void* context, PhysicalPageId id, Tokens tokens) noexcept {
        const auto& pages = *static_cast<const Pages*>(context);
        ++pages.calls;
        CHECK(id < pages.data.size());
        const auto& page = pages.data[id];
        return std::equal(page.begin(), page.end(), tokens.begin(), tokens.end());
    }
};

void collisions() {
    for (bool external : {false, true}) {
        Pages pages;
        pages.data[0].fill(12);
        pages.data[1].fill(23);
        pages.data[2].fill(77);
        pages.data[3] = pages.data[2];
        pages.data[4] = pages.data[1];
        TokenVerifier verifier{};
        if (external) verifier = {Pages::verify, &pages};
        PrefixHashIndex index(5, 16, verifier);

        const auto real = index.make_key({}, pages.data[1], 7);
        auto borrowed = pages.data[0];
        auto impostor = index.make_key({}, borrowed, 7);
        impostor.hash = real.hash;
        const auto a = index.insert(impostor, 0);
        CHECK(a.status == InsertStatus::Inserted && !index.lookup(real));
        CHECK(!index.release(real));
        // Alter only the last token while retaining the original digest.
        borrowed.back() ^= 1;
        CHECK(!index.lookup(impostor));
        borrowed.back() ^= 1;
        const auto b = index.insert(real, 1);
        CHECK(b.status == InsertStatus::Inserted && a.entry.prefix.id != b.entry.prefix.id);
        CHECK(index.lookup(impostor).value().page == 0 && index.lookup(real).value().page == 1);

        // Even identical children of parents with colliding hashes must differ.
        const auto ca = index.make_key(a.entry.prefix, pages.data[2], 7);
        const auto cb = index.make_key(b.entry.prefix, pages.data[3], 7);
        CHECK(ca.hash == cb.hash);
        CHECK(index.insert(ca, 2).status == InsertStatus::Inserted);
        CHECK(!index.lookup(cb));
        std::array<Token, 32> input;
        std::copy_n(real.tokens.begin(), 16, input.begin());
        std::copy_n(cb.tokens.begin(), 16, input.begin() + 16);
        std::array<PhysicalPageId, 2> out{};
        CHECK(index.match_longest_prefix(input, out, 7) == 1 && out[0] == 1);
        CHECK(index.insert(cb, 3).status == InsertStatus::Inserted);
        CHECK(index.match_longest_prefix(input, out, 7) == 2 && out[1] == 3);

        auto other_salt = real;
        other_salt.salt = 8;
        CHECK(!index.lookup(other_salt));
        CHECK(index.insert(other_salt, 4).status == InsertStatus::Inserted);
        CHECK(index.lookup(other_salt).value().page == 4);
        const auto duplicate = index.insert(real, 6);
        CHECK(duplicate.status == InsertStatus::Retained && duplicate.entry.page == 1);
        CHECK(duplicate.entry.prefix.id == b.entry.prefix.id && duplicate.entry.ref_count == 2);
        CHECK(index.lookup(real).value().ref_count == 2);
        CHECK(index.release(impostor) && !index.lookup(impostor));
        CHECK(index.lookup(real).value().page == 1 && index.lookup(ca).value().page == 2);
        CHECK(index.release(real) && index.release(real));
        CHECK(!index.lookup(real) && index.lookup(other_salt).value().page == 4);
        // Reusing a physical id and record must never restore an old child.
        const auto again = index.insert(real, 1);
        CHECK(again.entry.prefix.id != b.entry.prefix.id);
        CHECK(index.match_longest_prefix(input, out, 7) == 1);
        CHECK(index.release(cb) && index.release(ca));
        CHECK((pages.calls != 0) == external);
    }
}

void prefix() {
    for (const std::size_t n : {16U, 32U, 64U}) {
        PrefixHashIndex index(6, n);
        std::array<Token, 256> input{};
        std::iota(input.begin(), input.end(), 1024U);
        const auto tokens = Tokens(input).first(4 * n);
        constexpr std::array<PhysicalPageId, 3> ids{UINT32_MAX, 0, 82};
        std::array<BlockKey, 3> keys;
        Prefix parent{};
        for (std::size_t i = 0; i < keys.size(); ++i) {
            keys[i] = index.make_key(parent, tokens.subspan(n * i, n), 11);
            const auto result = index.insert(keys[i], ids[i]);
            CHECK(result.status == InsertStatus::Inserted);
            parent = result.entry.prefix;
        }
        std::array<PhysicalPageId, 4> out{5, 5, 5, 5};
        CHECK(index.match_longest_prefix(tokens, out, 11) == 3);
        CHECK(std::equal(ids.begin(), ids.end(), out.begin()) && out[3] == 5);
        CHECK(index.match_longest_prefix(tokens.first(3 * n - 1), out, 11) == 2);
        CHECK(index.match_longest_prefix(tokens, std::span(out).first(1), 11) == 1);
        CHECK(index.match_longest_prefix(tokens, {}, 11) == 0);
        CHECK(index.match_longest_prefix({}, out, 11) == 0);
        CHECK(index.match_longest_prefix(tokens, out, 12) == 0);
        input[n + 2] ^= 1U;
        CHECK(index.match_longest_prefix(tokens, out, 11) == 1);
        input[n + 2] ^= 1U;
        CHECK(index.lookup(keys[0]).value().ref_count == 1);
        for (std::size_t i = keys.size(); i > 0; --i) {
            CHECK(index.release(keys[i - 1]));
            CHECK(index.match_longest_prefix(tokens, out, 11) == i - 1);
        }
    }
}

void deletion() {
    Page page{};
    for (const std::uint32_t cap : {1U, 2U, 7U, 32U, 63U}) {
        // Equal folded hash bits put every key at the last bucket. Fill every
        // slot, then repeatedly cut holes at the head, middle and tail.
        auto key = [&](std::uint32_t i) {
            const auto lo = (std::uint64_t{i} << 32) | (i ^ UINT32_MAX);
            return BlockKey{{lo, 0}, page};
        };
        PrefixHashIndex index(cap, 16);
        CHECK(index.capacity() == cap);
        std::array<PhysicalPageId, 63> live{};
        for (std::uint32_t i = 0; i < cap; ++i) {
            live[i] = i;
            CHECK(index.insert(key(i), i).status == InsertStatus::Inserted);
        }
        for (std::uint32_t i = cap; i < cap * 4; ++i) {
            CHECK(index.insert(key(i), i).status == InsertStatus::Full);
            CHECK(!index.release(key(i)));
            const auto cut = i % 3 == 0 ? 0 : (i % 3 == 1 ? cap / 2 : cap - 1);
            const auto old = live[cut];
            CHECK(index.release(key(old)) && !index.lookup(key(old)));
            CHECK(index.size() == cap - 1);
            std::move(live.begin() + cut + 1, live.begin() + cap, live.begin() + cut);
            live[cap - 1] = i;
            CHECK(index.insert(key(i), i).status == InsertStatus::Inserted);
            for (std::uint32_t j = 0; j < cap; ++j) {
                const auto hit = index.lookup(key(live[j]));
                CHECK(hit && hit->page == live[j] && hit->ref_count == 1);
            }
        }
    }
    // Homes 0, 1, 0 force a swap. Deleting the new winner must bring the
    // displaced key back home and stop before the next undisturbed bucket.
    PrefixHashIndex index(4, 16);
    const std::array<BlockKey, 4> keys{{
        {{0, 0}, page}, {{0x40000000, 0}, page},
        {{1, 0}, page}, {{0xc0000000, 0}, page}
    }};
    for (std::uint32_t i = 0; i < keys.size(); ++i) {
        CHECK(index.insert(keys[i], i).status == InsertStatus::Inserted);
    }
    CHECK(index.release(keys[2]) && index.release(keys[0]));
    CHECK(index.lookup(keys[1]).value().page == 1 && index.lookup(keys[3]).value().page == 3);
}

void differential() {
    constexpr std::uint32_t pool = 1501;
    PrefixHashIndex index(1021, 16);
    struct Value {
        PhysicalPageId page;
        std::uint32_t refs;
    };
    // Here token 0 uniquely identifies a page, independently of its hash.
    std::unordered_map<std::uint32_t, Value> model;
    std::array<Page, pool> pages{};
    std::mt19937_64 rng(0x9352a7bc);
    for (std::uint32_t i = 0; i < pool; ++i) {
        for (auto& token : pages[i]) token = static_cast<Token>(rng());
        pages[i][0] = i;
    }
    auto key = [&](std::uint32_t i) {
        // Force many exact hash collisions in addition to bucket collisions.
        return BlockKey{{(i % 601) * 0xadc94bf3U, 0}, pages[i]};
    };
    auto check = [&](std::uint32_t i) {
        const auto hit = index.lookup(key(i));
        const auto it = model.find(i);
        CHECK(hit.has_value() == (it != model.end()));
        if (hit) CHECK(hit->page == it->second.page && hit->ref_count == it->second.refs);
    };
    unsigned full = 0, removed = 0, retained = 0;
    for (std::uint32_t op = 0; op < 50000; ++op) {
        const auto i = static_cast<std::uint32_t>(rng() % pool);
        auto it = model.find(i);
        const auto action = rng() % 100;
        if (action < 36) {
            auto result = index.insert(key(i), op);
            if (it != model.end()) {
                CHECK(result.status == InsertStatus::Retained);
                CHECK(result.entry.page == it->second.page);
                ++it->second.refs;
                ++retained;
            } else if (model.size() == index.capacity()) {
                CHECK(result.status == InsertStatus::Full);
                ++full;
            } else {
                CHECK(result.status == InsertStatus::Inserted);
                model.emplace(i, Value{op, 1});
            }
        } else if (action < 72) {
            CHECK(index.release(key(i)) == (it != model.end()));
            if (it != model.end() && --it->second.refs == 0) {
                model.erase(it);
                ++removed;
            }
        }
        CHECK(index.size() == model.size());
        check(i);
        if (op % 1000 == 999) {
            for (std::uint32_t j = 0; j < pool; ++j) check(j);
        }
    }
    CHECK(full && removed && retained);
    std::printf("50000 operations, %u full, %u removed, %u retained\n", full, removed, retained);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view name(argv[1]);
    if (name == "vectors") vectors();
    else if (name == "sensitivity") sensitivity();
    else if (name == "avalanche") avalanche();
    else if (name == "avx2") avx2();
    else if (name == "collisions") collisions();
    else if (name == "prefix") prefix();
    else if (name == "deletion") deletion();
    else if (name == "differential") differential();
    else return EXIT_FAILURE;
}
