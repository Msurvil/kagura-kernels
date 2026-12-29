#include "check.hpp"
#include "prompt_skip/gate.hpp"

#include <array>
#include <cmath>
#include <numeric>
#include <random>

namespace ps = prompt_skip;

int main() {
    ps::Config c{1, 0, 0, 1, 2, 0.375};
    ps::Gate gate(c, 11);
    const std::array<float, 11> x{0, 0, 2, 3, 2, 1, 0, 0, 0, 0, 0};
    const std::array<float, 11> d{0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0};
    const std::array<float, 22> p{0,0, 1,0, 1,0, 1,0, 0.5f,0.5f, 1,0, 1,0, 1,0, 1,0, 0,0, 0,0};
    const auto plan = gate.route(11, 0, {1, 2, x, p, d});
    CHECK(::test::same(plan.indices, std::array{0, 3, 4, 7, 9, 10}));
    CHECK(::test::same(plan.keep_mask, std::array{1,0,0,1,1,0,0,1,0,1,1}));
    const double bonus = std::log(2.0);
    CHECK(std::abs(plan.diagnostics.retained_salience - (9 + bonus) / (12 + bonus)) < 1e-15);

    c.weights = {0, 0, 0};
    ps::Gate tied(c, 11);
    const auto zeros = tied.route(11, 0);
    CHECK(::test::same(zeros.indices, std::array{0, 1, 2, 3, 9, 10}));
    CHECK(zeros.diagnostics.retained_salience == 0.375);

    // Cross-check partial selection against a stable full sort with frequent ties.
    std::mt19937 gen(321);
    c.weights = {1, 0, 0};
    for (double ratio : {0.0, 0.01, 0.125, 0.3, 0.5, 0.99, 1.0}) {
        c.keep_ratio = ratio;
        ps::Gate dynamic(c, 132);
        for (std::size_t n = 4; n <= 132; ++n) {
            std::vector<float> values(n);
            for (auto& value : values) {
                value = static_cast<float>(gen() % 7);
            }
            std::vector<std::size_t> reference(n - 3);
            std::iota(reference.begin(), reference.end(), std::size_t{1});
            std::stable_sort(reference.begin(), reference.end(), [&](auto a, auto b) {
                return values[a] > values[b];
            });
            reference.resize(static_cast<std::size_t>(std::ceil(ratio * (n - 3))));
            reference.insert(reference.end(), {0, n - 2, n - 1});
            std::sort(reference.begin(), reference.end());
            const ps::Features f{1, 0, values, {}, {}};
            const auto result = dynamic.route(n, 0, f);
            CHECK(::test::same(result.indices, reference));
            CHECK(::test::same(dynamic.route(n, 0, f).indices, reference));
        }
    }

    // Retain one salient row above the 16-bit boundary plus both guards.
    constexpr std::size_t length = 65540;
    c.keep_ratio = 0.00001;
    ps::Gate long_gate(c, length);
    std::vector<float> values(length, 0.0f);
    values[65536] = -2.0f;
    const auto long_plan = long_gate.route(length, 0, {1, 0, values});
    CHECK(::test::same(long_plan.indices, std::array<std::size_t, 4>{0, 65536, 65538, 65539}));
    CHECK(long_plan.skipped() == length - 4);
    CHECK(long_plan.diagnostics.retained_salience == 1.0);
    values[65537] = 3.0f;
    CHECK(long_gate.route(length, 0, {1, 0, values}).indices[1] == 65537);
}
