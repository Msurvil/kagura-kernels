#include "check.hpp"

#include <array>
#include <limits>

using BF = rope::BFloat16;

static_assert(BF(1.0f).bits == 0x3f80);
static_assert(BF(-0.0f).bits == 0x8000);
static_assert(BF(std::bit_cast<float>(0x3f808000u)).bits == 0x3f80);
static_assert(BF(std::bit_cast<float>(0x3f818000u)).bits == 0x3f82);
static_assert(BF(std::bit_cast<float>(0xbf818000u)).bits == 0xbf82);
static_assert(BF(std::bit_cast<float>(0x7f800001u)).bits == 0x7fc0);
static_assert(BF(std::numeric_limits<float>::max()).bits == 0x7f80);

int main() {
    for (unsigned i = 0; i < 65536; ++i) {
        BF x;
        x.bits = static_cast<std::uint16_t>(i);
        const bool nan = (i & 0x7fffu) > 0x7f80u;
        CHECK(BF(static_cast<float>(x)).bits == (nan ? (i | 0x40u) : i));
    }

    constexpr std::array<std::size_t, 7> ids{0, 128, 42, 250, 3, 128, 17};
    for (const auto d : {2u, 16u, 30u, 32u, 66u, 128u, 130u}) {
        const rope::Cache cache({d, 10000, 60, 251, rope::Scaling::yarn, 32, 1, true});
        const auto n = d * ids.size() * 5;
        auto fp32 = test::inputs(n, d);
        std::vector<BF> data(n + 2, BF(-99.0f));
        for (std::size_t i = 0; i < n; ++i) {
            data[i + 1] = BF(fp32[i]);
            fp32[i] = static_cast<float>(data[i + 1]);
        }
        const auto src = std::span<const BF>(data).subspan(1, n);
        for (auto layout : test::layouts) {
            const rope::Batch batch{ids.size(), 5, layout, 0, ids};
            auto expected = fp32;
            rope::rotate_inplace(cache, batch, expected, rope::Backend::scalar);
            std::vector<BF> scalar(n), out(n);
            rope::rotate(cache, batch, src, scalar, rope::Backend::scalar);
            rope::rotate(cache, batch, src, out);
            auto inplace = data;
            rope::rotate_inplace(cache, batch, std::span(inplace).subspan(1, n));
            CHECK(inplace.front().bits == data.front().bits && inplace.back().bits == data.back().bits);
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(scalar[i].bits == BF(expected[i]).bits);
                CHECK(out[i].bits == scalar[i].bits);
                CHECK(inplace[i + 1].bits == scalar[i].bits);
            }
        }
    }
    // A quiet NaN with all high payload bits set must stay a NaN after SIMD packing.
    const rope::Cache cache({32, 10000, 2, 2});
    std::array<BF, 32> values{};
    for (auto& v : values) {
        v.bits = 0xffff;
    }
    rope::rotate_inplace(cache, {1, 1, rope::Layout::half_split, 1}, values);
    for (auto v : values) {
        CHECK(std::isnan(static_cast<float>(v)));
    }
}
