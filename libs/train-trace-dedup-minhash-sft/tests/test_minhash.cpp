#include "check.hpp"
#include "trace_dedup/minhash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

using namespace trace_dedup;

int main() {
    std::array<Shingle, 128> buf{}, tmp{};
    const auto tokens = shingles_into("a b c d e f g", buf);
    CHECK(tokens.size() == 3);
    for (auto sub : {"a b c d e", "b c d e f", "c d e f g"}) {
        auto key = shingles_into(sub, tmp);
        CHECK(key.size() == 1 && std::binary_search(tokens.begin(), tokens.end(), key[0]));
    }
    CHECK(shingles_into("a a a a a a", buf).size() == 1);
    CHECK(shingles_into("a 'b c' d", buf, {2}).size() == 2);
    CHECK(shingles_into("", buf).empty());
    CHECK(jaccard({}, {}) == 1);
    CHECK(jaccard(shingles_into("a", buf), {}) == 0);
    CHECK(jaccard(shingles_into("a", buf), shingles_into("b", tmp)) == 0);
    const Shingling bytes{5, Unit::byte};
    const auto a = shingles_into("abcdefg", buf, bytes);
    const auto b = shingles_into("bcdefgh", tmp, bytes);
    CHECK(a.size() == 3 && b.size() == 3 && jaccard(a, b) == 0.5);
    CHECK(shingles_into("abababab", buf, bytes).size() == 2);

    const MinHasher hasher;
    constexpr auto p = MinHasher::prime;
    constexpr Shingle edge[] = {0, 1, p - 1, p, p + 1, std::numeric_limits<Shingle>::max()};
    const auto sig = hasher.signature(edge);
    CHECK(sig[0] == 2733921972U && sig[1] == 120096524U && sig[127] == 323818112U);
    std::uint64_t weighted = 0;
    for (std::size_t i = 0; i < num_hashes; ++i) {
        CHECK(sig[i] < p);
        weighted += std::uint64_t{sig[i]} * (i + 1);
    }
    CHECK(weighted == 6055807423411ULL);
    CHECK(hasher.signature(edge) == sig);
    CHECK(MinHasher(42).signature(edge) != sig);
    CHECK(MinHasher::estimate(sig, sig) == 1);
    CHECK(MinHasher::estimate(sig, hasher.signature({})) == 0);

    auto average = [](auto x, auto y) {
        double sum = 0;
        for (unsigned seed = 0; seed < 64; ++seed) {
            const MinHasher trial(seed);
            sum += MinHasher::estimate(trial.signature(x), trial.signature(y));
        }
        return sum / 64;
    };
    // Affine maps alone can bias consecutive integers. Check the exact count
    // from direct modular arithmetic, then measure accuracy on actual keys.
    std::iota(buf.begin(), buf.end(), Shingle{0});
    CHECK(average(std::span(buf).first(90), std::span(buf).subspan(10, 90)) == 5988.0 / 8192);
    std::array<char, 100> bytes_in{};
    std::iota(bytes_in.begin(), bytes_in.end(), char{0});
    const std::string_view input(bytes_in.data(), bytes_in.size());
    const auto x = shingles_into(input.substr(0, 90), buf, {1, Unit::byte});
    const auto y = shingles_into(input.substr(10), tmp, {1, Unit::byte});
    CHECK(jaccard(x, y) == 0.8);
    CHECK(std::abs(average(x, y) - jaccard(x, y)) < 0.035);
}
