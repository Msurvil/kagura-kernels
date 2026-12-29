// SPDX-License-Identifier: MIT
#include <checksum/checksum.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace checksum;
using Bytes = std::vector<std::uint8_t>;

constexpr std::array crc_paths{Crc32cBackend::Scalar, Crc32cBackend::SSE42, Crc32cBackend::Auto};
constexpr std::array hash_paths{FastHashBackend::Scalar, FastHashBackend::AVX2, FastHashBackend::Auto};

void check(bool ok, const char* what, int line, std::size_t n = 0, std::size_t index = 0) {
    if (!ok) {
        std::cerr << "line " << line << " failed " << what << " (length " << n
                  << ", index " << index << ")\n";
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK(expr, ...) check((expr), #expr, __LINE__ __VA_OPT__(,) __VA_ARGS__)

Bytes random_bytes(std::size_t size) {
    Bytes data(size);
    std::uint32_t x = 1234567;
    for (auto& b : data) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        b = static_cast<std::uint8_t>(x);
    }
    return data;
}

// Bit-at-a-time reference, independent of the lookup tables and GF(2) code.
std::uint32_t append_byte(std::uint32_t crc, std::uint8_t byte) {
    crc = ~crc ^ byte;
    for (unsigned i = 0; i < 8; ++i) {
        crc = (crc >> 1) ^ ((crc & 1) ? 0x82f63b78u : 0u);
    }
    return ~crc;
}

void test_crc() {
    // RFC 3720 Appendix B.4, expressed as numeric checksums (not wire order).
    Bytes ascending(32);
    for (unsigned i = 0; i < 32; ++i) {
        ascending[i] = static_cast<std::uint8_t>(i);
    }
    const Bytes descending(ascending.rbegin(), ascending.rend());
    const Bytes zeros(32), ones(32, 0xff);
    for (const auto path : crc_paths) {
        CHECK(crc32c(nullptr, 0, path) == 0);
        CHECK(crc32c("123456789", 9, path) == 0xe3069283u);
        CHECK(crc32c(zeros.data(), 32, path) == 0x8a9136aau);
        CHECK(crc32c(ones.data(), 32, path) == 0x62a8ab43u);
        CHECK(crc32c(ascending.data(), 32, path) == 0x46dd794eu);
        CHECK(crc32c(descending.data(), 32, path) == 0x113fdb5cu);
    }
    const auto large = random_bytes(1024 * 1024 + 13);
    std::uint32_t expected = 0;
    for (auto b : large) {
        expected = append_byte(expected, b);
    }
    for (const auto path : crc_paths) {
        CHECK(crc32c(large.data(), large.size(), path) == expected);
    }
}

void test_parity() {
    const auto data = random_bytes(4099 + 15);
    for (std::size_t offset = 0; offset < 16; ++offset) {
        const auto* p = data.data() + offset;
        std::uint32_t expected = 0;
        for (std::size_t n = 0; n <= 4099; ++n) {
            if (n) {
                expected = append_byte(expected, p[n - 1]);
            }
            CHECK(crc32c(p, n, Crc32cBackend::Scalar) == expected, n, offset);
            CHECK(crc32c(p, n, Crc32cBackend::SSE42) == expected, n, offset);
            CHECK(fast_hash64(p, n, FastHashBackend::Scalar) ==
                  fast_hash64(p, n, FastHashBackend::AVX2), n, offset);
        }
    }
    // Put the last byte immediately before the allocator's ASan red zone.
    for (std::size_t n = 1; n <= 129; ++n) {
        const auto exact = random_bytes(n);
        CHECK(crc32c(exact.data(), n) == crc32c(exact.data(), n, Crc32cBackend::Scalar), n);
        CHECK(fast_hash64(exact.data(), n) == fast_hash64(exact.data(), n, FastHashBackend::Scalar), n);
    }
}

template<class Hasher, class Backend, class Hash>
void splits(Backend path, const Bytes& data, Hash one_shot) {
    const auto* p = data.data();
    Hasher h(path);
    const auto empty = h.finalize();
    h.update(nullptr, 0);
    CHECK(h.finalize() == empty);
    constexpr std::size_t lengths[]{1, 8, 63, 64, 65, 129, 769, 3073, 4099};
    for (auto n : lengths) {
        const auto expected = one_shot(p, n);
        for (std::size_t cut = 0; cut <= n; ++cut) {
            h.reset();
            h.update(p, cut);
            CHECK(h.finalize() == one_shot(p, cut), n, cut);
            h.update(nullptr, 0);
            h.update(p + cut, n - cut);
            CHECK(h.finalize() == expected, n, cut);
            CHECK(h.finalize() == expected, n, cut);
        }
    }
    constexpr std::size_t steps[]{1, 3, 7, 8, 31, 63, 64, 65, 255, 777, 4096, 65535};
    for (auto step : steps) {
        h.reset();
        CHECK(h.finalize() == empty);
        for (std::size_t i = 0; i < data.size(); i += step) {
            h.update(p + i, std::min(step, data.size() - i));
        }
        CHECK(h.finalize() == one_shot(p, data.size()), data.size(), step);
    }
}

void test_streaming() {
    const auto data = random_bytes(262147);
    for (auto path : crc_paths) {
        splits<Crc32cHasher>(path, data, [](auto p, auto n) {
            return crc32c(p, n, Crc32cBackend::Scalar);
        });
    }
    for (auto path : hash_paths) {
        splits<FastHash64>(path, data, [](auto p, auto n) {
            return fast_hash64(p, n, FastHashBackend::Scalar);
        });
    }
}

void test_combine() {
    const auto data = random_bytes(4099);
    const auto* p = data.data();
    const auto n = data.size();
    const auto expected = crc32c(p, n, Crc32cBackend::Scalar);
    for (std::size_t cut = 0; cut <= n; ++cut) {
        const auto a = crc32c(p, cut);
        const auto b = crc32c(p + cut, n - cut);
        CHECK(crc32c_combine(a, b, n - cut) == expected, n, cut);
    }
    std::uint32_t combined = 0;
    for (std::size_t i = 0; i < n; i += 137) {
        const auto count = std::min<std::size_t>(137, n - i);
        combined = Crc32cHasher::combine(combined, crc32c(p + i, count), count);
    }
    CHECK(combined == expected);

    // Advance by a repeated byte run as two halves and as one whole.
    // This exercises every bit of the length, without allocating giant shards.
    auto run = crc32c(p, 1);
    for (unsigned bit = 1; bit < 64; ++bit) {
        const auto half = std::uint64_t{1} << (bit - 1);
        const auto twice = crc32c_combine(run, run, half);
        const auto once = crc32c_combine(expected, run, half);
        CHECK(crc32c_combine(expected, twice, half * 2) ==
              crc32c_combine(once, run, half), bit);
        run = twice;
    }
}

void test_fast() {
    // Independently computed with arbitrary-precision arithmetic, masking
    // each product and rotation to 64 bits. The same vectors run on all ABIs.
    struct Vector { std::size_t size; std::uint64_t digest; };
    constexpr Vector vectors[] = {
        {0, 0xa7df4873271c3213ULL}, {1, 0x45b8123dffdf8d4dULL},
        {7, 0x3b76bac5b653f3f9ULL}, {8, 0x7a7ba18033cbe48bULL},
        {9, 0x2822fbe88885b6edULL}, {31, 0x979f7fa69212a429ULL},
        {63, 0xea08cebcd0f0120cULL}, {64, 0x1e85595b8bd184b4ULL},
        {65, 0x6b5a695362db77c2ULL}, {127, 0xc9aa14e9806b60afULL},
        {128, 0x58e65aba7e677946ULL}, {129, 0x2ef9513ea86eed36ULL},
        {255, 0x3eacd54078e0d695ULL}, {4099, 0xc0814080d84010afULL},
        {65537, 0x78d983dd217b403aULL},
    };
    Bytes pattern(65537);
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<std::uint8_t>(131 * i + (i >> 3) + 17);
    }
    for (auto path : hash_paths) {
        CHECK(fast_hash64(nullptr, 0, path) == vectors[0].digest);
        CHECK(fast_hash64("123456789", 9, path) == 0x145ad1eccac4423bULL);
        for (const auto& v : vectors) {
            CHECK(fast_hash64(pattern.data(), v.size, path) == v.digest, v.size);
        }
    }

    // Entire stripes must contribute in order, even when most bytes are zero.
    Bytes sparse(64 * 128, 0);
    const auto zero_hash = fast_hash64(sparse.data(), sparse.size());
    CHECK(zero_hash != fast_hash64(sparse.data(), sparse.size() - 1));
    CHECK(zero_hash != fast_hash64(sparse.data(), sparse.size() - 64));
    std::array<std::uint64_t, 128> positions{};
    for (std::size_t i = 0; i < positions.size(); ++i) {
        sparse[i * 64] = 1;
        positions[i] = fast_hash64(sparse.data(), sparse.size());
        CHECK(positions[i] != zero_hash);
        sparse[i * 64] = 0;
    }
    std::sort(positions.begin(), positions.end());
    CHECK(std::adjacent_find(positions.begin(), positions.end()) == positions.end());

    std::array<unsigned, 64> changes{};
    unsigned trials = 0;
    unsigned total = 0;
    constexpr std::size_t lengths[]{7, 63, 64, 65, 128, 257, 1024};
    for (auto n : lengths) {
        auto data = random_bytes(n);
        const auto before = fast_hash64(data.data(), n);
        for (std::size_t i = 0; i < 8 * n; ++i) {
            const auto flip = static_cast<std::uint8_t>(1u << (i % 8));
            data[i / 8] ^= flip;
            const auto diff = before ^ fast_hash64(data.data(), n);
            data[i / 8] ^= flip;
            CHECK(diff != 0, n, i);
            ++trials;
            total += static_cast<unsigned>(std::popcount(diff));
            for (unsigned bit = 0; bit < 64; ++bit) {
                changes[bit] += static_cast<unsigned>((diff >> bit) & 1);
            }
        }
    }
    for (auto count : changes) {
        CHECK(count > trials * 0.45 && count < trials * 0.55);
    }
    std::cout << "Mean changed output bits per input bit flip = "
              << static_cast<double>(total) / trials << " of 64 (" << trials << " flips)\n";
}

void test_dispatch() {
    const auto crc = Crc32cHasher().backend();
    const auto hash = FastHash64().backend();
    CHECK(Crc32cHasher(Crc32cBackend::Scalar).backend() == Crc32cBackend::Scalar);
    CHECK(FastHash64(FastHashBackend::Scalar).backend() == FastHashBackend::Scalar);
    CHECK(Crc32cHasher(Crc32cBackend::SSE42).backend() == crc);
    CHECK(FastHash64(FastHashBackend::AVX2).backend() == hash);
    CHECK(crc != Crc32cBackend::Auto && hash != FastHashBackend::Auto);
#if !defined(TEST_X86) || !(defined(__x86_64__) || defined(_M_X64)) || defined(_M_ARM64EC)
    CHECK(crc == Crc32cBackend::Scalar);
    CHECK(hash == FastHashBackend::Scalar);
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    CHECK((crc == Crc32cBackend::SSE42) == (__builtin_cpu_supports("sse4.2") != 0));
    CHECK((hash == FastHashBackend::AVX2) == (__builtin_cpu_supports("avx2") != 0));
#endif
    std::cout << "CRC32C " << (crc == Crc32cBackend::SSE42 ? "SSE4.2" : "Scalar")
              << ", FastHash64 " << (hash == FastHashBackend::AVX2 ? "AVX2" : "Scalar") << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return EXIT_FAILURE;
    }
    const std::string_view suite(argv[1]);
    if (suite == "crc") test_crc();
    else if (suite == "parity") test_parity();
    else if (suite == "streaming") test_streaming();
    else if (suite == "combine") test_combine();
    else if (suite == "fast") test_fast();
    else if (suite == "dispatch") test_dispatch();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
