#include "check.hpp"

#include <bit>
#include <vector>

using prefill::BFloat16;

static_assert(BFloat16{1.0f}.bits == 0x3f80);
static_assert(BFloat16{-0.0f}.bits == 0x8000);
static_assert(BFloat16{std::bit_cast<float>(0x3f808000u)}.bits == 0x3f80);
static_assert(BFloat16{std::bit_cast<float>(0x3f818000u)}.bits == 0x3f82);
static_assert(BFloat16{std::bit_cast<float>(0xbf818000u)}.bits == 0xbf82);
static_assert(BFloat16{std::bit_cast<float>(0x7f800001u)}.bits == 0x7fc0);
static_assert(static_cast<float>(BFloat16{1.5f}) == 1.5f);

int main() {
    for (const auto dim : test::dimensions) {
        std::vector<float> a(dim), b(dim), out(dim);
        std::vector<BFloat16> buffer(dim + 2, BFloat16{-42.0f});
        const auto bf = std::span{buffer}.subspan(1, dim);
        for (std::size_t i = 0; i < dim; ++i) {
            const auto sign = (i & 2) ? 0x80000000u : 0u;
            const auto word = 0x3f008000u + (static_cast<std::uint32_t>(i) << 16);
            a[i] = std::bit_cast<float>(sign | word);
            b[i] = -static_cast<float>(i) / 73;
        }
        const std::array splits{prefill::Split{a, {3, 1}}, prefill::Split{b, {2, 2}},
                                 prefill::Split{a, {1, 5}}, prefill::Split{b, {5, 2}}};
        for (const auto backend : test::available_backends()) {
            for (const auto order : test::orders) {
                for (std::size_t k = 0; k <= splits.size(); ++k) {
                    const auto inputs = std::span{splits}.first(k);
                    const auto full = prefill::merge(inputs, out, order, backend);
                    const auto compact = prefill::merge(inputs, bf, order, backend);
                    CHECK(full && compact);
                    CHECK(full.stats.lse() == compact.stats.lse());
                    for (std::size_t i = 0; i < dim; ++i) {
                        CHECK(bf[i].bits == BFloat16{out[i]}.bits);
                    }
                    CHECK(buffer.front().bits == BFloat16{-42.0f}.bits);
                    CHECK(buffer.back().bits == BFloat16{-42.0f}.bits);
                }
            }
        }
    }
}
