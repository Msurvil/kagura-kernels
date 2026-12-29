#include "check.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>

int main() {
    std::array<float, 128> a{}, b{}, poison{}, out{};
    poison.fill(std::numeric_limits<float>::quiet_NaN());
    for (std::size_t i = 0; i < out.size(); ++i) {
        a[i] = -static_cast<float>(i) / 13;
        b[i] = static_cast<float>(i) / 11;
    }
    const prefill::Split empty{};
    const prefill::Split zero_mass{poison, {10000, 0}};
    const auto no_lse = prefill::Split::from_lse({}, prefill::masked);
    const prefill::Split low{a, {-1000, 8}};
    const prefill::Split high{b, {1000, 1}};
    const std::array masked{empty, no_lse, zero_mass, prefill::Split{{}, {prefill::masked, 1}}};

    for (const auto backend : test::available_backends()) {
        for (const auto order : test::orders) {
            for (const auto splits : {std::span<const prefill::Split>{masked},
                                       std::span<const prefill::Split>{}}) {
                out.fill(-7);
                const auto result = prefill::merge(splits, out, order, backend);
                CHECK(result);
                CHECK(result.stats.max == prefill::masked && result.stats.sum_exp == 0);
                CHECK(result.stats.lse() == prefill::masked);
                CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0; }));
            }
            const std::array one{low};
            const std::array surrounded{zero_mass, no_lse, empty, low, empty, empty, zero_mass};
            for (const auto splits : {std::span<const prefill::Split>{one},
                                       std::span<const prefill::Split>{surrounded}}) {
                const auto result = prefill::merge(splits, out, order, backend);
                CHECK(result && result.stats.max == -1000 && result.stats.sum_exp == 8);
                for (std::size_t i = 0; i < out.size(); ++i) {
                    CHECK(std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(a[i]));
                }
            }
            for (const auto& splits : {std::array{low, high, no_lse},
                                       std::array{high, empty, low}}) {
                const auto result = prefill::merge(splits, out, order, backend);
                CHECK(result && result.stats.lse() == 1000);
                CHECK(out == b);
            }
            const std::array close{prefill::Split::from_lse(a, 1000),
                                   prefill::Split::from_lse(b, 1000 + 1e-5)};
            const auto result = prefill::merge(close, out, order, backend);
            CHECK(result);
            const double w = std::exp(-1e-5);
            CHECK(test::near(result.stats.lse(), 1000 + std::log1p(std::exp(1e-5))));
            for (std::size_t i = 0; i < out.size(); ++i) {
                CHECK(test::near(out[i], (w * a[i] + b[i]) / (1 + w), 1e-6));
            }
        }
    }
}
