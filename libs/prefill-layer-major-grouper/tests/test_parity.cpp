#include "support.hpp"
#include "prefill/rows.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <type_traits>

namespace test {

template<class T>
void parity(std::size_t width) {
    test::Fixture f({51, 19, 6});
    std::mt19937 rng(311);
    std::uniform_real_distribution<float> signed_value(-2.0f, 2.0f);
    for (std::size_t i = 0; i < f.ids.size(); ++i) {
        f.ids[i] = static_cast<std::uint16_t>(rng() % f.shape.experts);
        f.weights[i] = signed_value(rng);
    }
    const auto b = f.run();
    const auto lanes = f.shape.tokens * width;
    const auto expanded = f.shape.routes() * width;
    // Offset each span by one element to exercise unaligned SIMD access.
    std::vector<T> input(lanes + 1), output(expanded + 1), copy(expanded + 1);
    for (auto& x : input) {
        if constexpr (std::is_same_v<T, float>) {
            x = signed_value(rng);
        } else {
            x = prefill::BFloat16::from_float(signed_value(rng));
        }
    }
    const auto source = std::span(input).subspan(1);
    auto grouped = std::span(output).subspan(1);
    auto other = std::span(copy).subspan(1);
    CHECK(prefill::gather(b, width, source, grouped) == prefill::Status::ok);
    CHECK(prefill::gather(b, width, source, other, prefill::Kernel::scalar) == prefill::Status::ok);
    CHECK(std::memcmp(copy.data(), output.data(), copy.size() * sizeof(T)) == 0);

    std::vector<float> expected(lanes + 1);
    for (auto& x : expected) {
        x = signed_value(rng);
    }
    auto actual = expected;
    auto scalar = expected;
    // Change each grouped element, as an expert would, before reducing.
    for (std::size_t i = 0; i < expanded; ++i) {
        float x = signed_value(rng);
        if constexpr (std::is_same_v<T, float>) {
            grouped[i] = x;
        } else {
            grouped[i] = prefill::BFloat16::from_float(x);
            x = grouped[i].to_float();
        }
        const auto p = i / width;
        const auto dest = 1 + b.token_indices[p] * width + i % width;
        expected[dest] = std::fma(b.gate_weights[p], x, expected[dest]);
    }
    CHECK(prefill::scatter_add(b, width, grouped, std::span(scalar).subspan(1),
                               prefill::Kernel::scalar) == prefill::Status::ok);
    CHECK(prefill::scatter_add(b, width, grouped, std::span(actual).subspan(1)) == prefill::Status::ok);
    CHECK(std::memcmp(scalar.data(), expected.data(), expected.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)) == 0);
}

} // namespace test

int main() {
    using BF = prefill::BFloat16;
    static_assert(sizeof(BF) == 2 && BF{0x3f80}.to_float() == 1.0f);
    static_assert(BF::from_float(-0.0f).bits == 0x8000u);
    static_assert(BF::from_float(std::bit_cast<float>(0x3f808000u)).bits == 0x3f80u);
    static_assert(BF::from_float(std::bit_cast<float>(0x3f818000u)).bits == 0x3f82u);
    static_assert(BF::from_float(std::bit_cast<float>(0x7f800001u)).bits == 0x7fc0u);
    for (std::uint32_t word = 0; word <= 65535; ++word) {
        CHECK(test::bits(BF{static_cast<std::uint16_t>(word)}.to_float()) == word << 16);
    }
    for (const std::size_t width : {1, 7, 8, 9, 15, 16, 17, 31, 32, 65, 128, 257, 1024}) {
        test::parity<float>(width);
        test::parity<BF>(width);
    }

    // (1 + 2^-23)(1 - 2^-23) - 1 rounds to zero with a separate multiply.
    test::Fixture one({1, 8, 1});
    one.weights[0] = 1.0f + 0x1p-23f;
    const auto buckets = one.run();
    std::array<float, 9> input{}, sum{};
    input.fill(1.0f - 0x1p-23f);
    for (const auto kernel : {prefill::Kernel::automatic, prefill::Kernel::scalar}) {
        sum.fill(-1.0f);
        CHECK(prefill::scatter_add(buckets, 9, input, sum, kernel) == prefill::Status::ok);
        for (const float value : sum) {
            CHECK(value == -0x1p-46f);
        }
    }
}
