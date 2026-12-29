#include "check.hpp"
#include "longctx/index.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <stdexcept>

using namespace longctx;

static float reference(std::span<const float> q, std::span<const float> x) {
    float s[8]{};
    for (std::size_t i = 0; i < q.size(); ++i) s[i % 8] = std::fma(q[i], x[i], s[i % 8]);
    for (int stride = 1; stride < 8; stride *= 2) {
        for (int j = 0; j < 8; j += stride * 2) s[j] += s[j + stride];
    }
    return s[0];
}

int main() {
    std::mt19937 rng(42);
    auto sample = [&] { return static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 317.0f; };
    const bool fast = avx2_available();
    for (std::size_t dim : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 29, 32, 62, 64, 95, 128, 129}) {
        const std::size_t tokens = dim == 32 ? 131072 : 1029;
        SparseBlockIndex index(dim, tokens);
        std::vector<float> keys(tokens * dim);
        std::generate(keys.begin(), keys.end(), sample);
        index.append(keys);
        std::vector<float> q(dim), scalar(index.blocks()), actual(index.blocks());
        QueryWorkspace a(index.blocks()), b(index.blocks());
        for (int rep = 0; rep < 12; ++rep) {
            std::generate(q.begin(), q.end(), sample);
            index.score(q, scalar, Backend::scalar);
            index.score(q, actual, fast && rep % 2 ? Backend::avx2 : Backend::automatic);
            for (std::size_t i = 0; i < actual.size(); ++i) {
                auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
                CHECK(bits(scalar[i]) == bits(reference(q, index.block(i).centroid)));
                CHECK(bits(actual[i]) == bits(scalar[i]));
            }
            CHECK(std::ranges::equal(index.select(q, 16, a), index.select(q, 16, b, Backend::scalar)));
        }
        if (!fast) CHECK(throws<std::runtime_error>([&] { index.score(q, actual, Backend::avx2); }));
    }
    CHECK(throws<std::invalid_argument>([] { score_rows({}, {}, {}); }));
    std::cout << (fast ? "AVX2/FMA matched scalar" : "Scalar fallback matched reference") << '\n';
}
