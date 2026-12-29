#include "check.hpp"
#include "prompt_skip/gate.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace ps = prompt_skip;

int main() {
    const bool simd = ps::avx2_available();
    std::printf("Comparing scalar with %s\n", simd ? "AVX2" : "automatic fallback");
    if (!simd) {
        CHECK_THROWS(std::invalid_argument, ps::Gate({}, 0, ps::Backend::avx2));
        CHECK_THROWS(std::invalid_argument, ps::score_tokens({}, {}, {}, ps::Backend::avx2));
    }
    const auto backend = simd ? ps::Backend::avx2 : ps::Backend::automatic;
    std::mt19937 gen(54321);
    constexpr std::size_t n = 73;
    constexpr std::size_t experts = 7;
    std::vector<float> p(n * experts);
    for (std::size_t i = 0; i < n; ++i) {
        unsigned left = 1024;
        for (std::size_t j = 0; j < experts; ++j) {
            const auto mass = j + 1 == experts ? left : gen() % (left + 1);
            left -= mass;
            p[i * experts + j] = static_cast<float>(mass) / 1024.0f;
        }
    }

    for (std::size_t width : {1, 2, 3, 4, 5, 7, 8, 11, 15, 16, 32, 33, 63, 127, 512, 4099}) {
        std::vector<float> data(n * width * 2 + 1);
        for (auto& x : data) {
            const auto exponent = static_cast<int>(gen() % 50) - 25;
            x = std::ldexp(static_cast<float>(static_cast<int>(gen() % 32769) - 16384), exponent);
        }
        auto tokens = std::span(data).subspan(1, n * width);
        auto deltas = std::span(data).last(n * width);
        const ps::Features f{width, experts, tokens, p, deltas};
        for (auto w : {ps::Weights{0.71f, 3.125f, 1.19f}, ps::Weights{1, 0, 0},
                       ps::Weights{0, 1, 0}, ps::Weights{0, 0, 1}}) {
            std::array<double, n> reference{}, fast{}, automatic{};
            ps::score_tokens(f, w, reference, ps::Backend::scalar);
            ps::score_tokens(f, w, fast, backend);
            ps::score_tokens(f, w, automatic);
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(std::bit_cast<std::uint64_t>(reference[i]) ==
                      std::bit_cast<std::uint64_t>(fast[i]));
                CHECK(std::bit_cast<std::uint64_t>(fast[i]) ==
                      std::bit_cast<std::uint64_t>(automatic[i]));
                long double square = 0;
                for (float x : tokens.subspan(i * width, width)) {
                    square += static_cast<long double>(x) * x;
                }
                if (w.token_norm == 1) {
                    CHECK(std::abs(std::sqrt(square) - fast[i]) <= 1e-13L * std::sqrt(square));
                }
            }
            const ps::Config c{2, 1, 0, 3, 7, 0.4, w};
            ps::Gate a(c, n, ps::Backend::scalar);
            ps::Gate b(c, n, backend);
            const auto scalar = a.route(n, 1, f);
            const auto accelerated = b.route(n, 1, f);
            CHECK(::test::same(scalar.indices, accelerated.indices));
            CHECK(::test::same(scalar.keep_mask, accelerated.keep_mask));
            CHECK(scalar.diagnostics.retained_salience == accelerated.diagnostics.retained_salience);
        }
    }
}
