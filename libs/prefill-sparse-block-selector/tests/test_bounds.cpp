#include "test.hpp"

#include <cmath>
#include <limits>

namespace test {

// Integer coordinates make the exact real dot product available even above
// 2^53. Each product is < 2^48 and the sum of magnitudes is < 2^57.
void integer_oracle(std::size_t size) {
    constexpr std::size_t dimensions = 257;
    constexpr std::size_t blocks = 19;
    prefill::Selector index(dimensions, size, size * blocks);
    test::Random random;
    using Row = std::array<float, dimensions>;
    std::vector<Row> keys(size * blocks);
    for (auto& row : keys) {
        for (auto& value : row) {
            value = static_cast<float>(random.next() & 0xffffffu);
        }
        index.append(row);
    }
    for (int trial = 0; trial < 9; ++trial) {
        Row q{};
        for (auto& value : q) {
            const float magnitude = static_cast<float>(random.next() & 0xffffffu);
            value = trial == 0 || (trial > 1 && (random.next() & 1)) ? -magnitude : magnitude;
        }
        for (const auto backend : test::backends()) {
            std::array<float, blocks> fp32{};
            std::array<double, blocks> fp64{};
            index.score_blocks(q, fp32, prefill::Score::upper, backend);
            index.score_blocks(q, fp64, prefill::Score::upper, backend);
            for (std::size_t t = 0; t < keys.size(); ++t) {
                std::int64_t dot = 0;
                for (std::size_t d = 0; d < dimensions; ++d) {
                    dot += static_cast<std::int64_t>(q[d]) * static_cast<std::int64_t>(keys[t][d]);
                }
                CHECK(static_cast<std::int64_t>(fp64[t / size]) >= dot);
                CHECK(static_cast<std::int64_t>(fp32[t / size]) >= dot);
            }
        }
    }
}

void extremes() {
    const float large = std::ldexp(1.f, 100);
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float limit = std::numeric_limits<float>::max();
    prefill::Selector index(3, 1, 4);
    index.append(std::array{large, 1.f, -large});
    index.append(std::array{tiny, 0.f, 0.f});
    index.append(std::array{limit, limit, limit});
    index.append(std::array{-limit, -limit, -limit});
    for (auto backend : test::backends()) {
        std::array<float, 4> f{};
        std::array<double, 4> g{};
        const std::array unit{1.f, 1.f, 1.f};
        index.score_blocks(unit, f, prefill::Score::upper, backend);
        index.score_blocks(unit, g, prefill::Score::upper, backend);
        CHECK(f[0] >= 1 && g[0] >= 1); // Nearest would lose the middle term.
        CHECK(std::isinf(f[2]) && f[2] > 0);
        CHECK(f[3] == -limit);
        CHECK(g[2] == 3.0 * limit && g[3] == -3.0 * limit);
        const std::array subnormal{tiny, 0.f, 0.f};
        index.score_blocks(subnormal, f, prefill::Score::upper, backend);
        index.score_blocks(subnormal, g, prefill::Score::upper, backend);
        CHECK(f[1] == tiny);
        CHECK(g[1] == static_cast<double>(tiny) * tiny);
    }
}

} // namespace test

int main() {
    test::integer_oracle(1);
    test::integer_oracle(7);
    test::integer_oracle(64);
    test::extremes();
}
