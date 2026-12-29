#include "check.hpp"

#include <array>

int main() {
    constexpr std::size_t pairs = 9;
    constexpr std::size_t heads = 3;
    constexpr std::array<std::size_t, 6> ids{17, 0, 3, 17, 30, 1};
    const rope::Cache cache({2 * pairs, 10000, 31, 31});
    const auto data = test::inputs(2 * pairs * heads * ids.size());
    for (const auto layout : test::layouts) {
        const bool split = layout == rope::Layout::half_split;
        const rope::Batch batch{ids.size(), heads, layout, 0, ids};
        std::vector<float> out(data.size());
        rope::rotate(cache, batch, data, out);
        for (std::size_t t = 0; t < ids.size(); ++t) {
            for (std::size_t h = 0; h < heads; ++h) {
                const auto offset = (t * heads + h) * 2 * pairs;
                for (std::size_t i = 0; i < pairs; ++i) {
                    const auto a = offset + (split ? i : 2 * i);
                    const auto b = a + (split ? pairs : 1);
                    const double angle = static_cast<double>(ids[t]) /
                                         std::pow(10000.0, static_cast<double>(i) / pairs);
                    NEAR(out[a], data[a] * std::cos(angle) - data[b] * std::sin(angle), 2e-7);
                    NEAR(out[b], data[a] * std::sin(angle) + data[b] * std::cos(angle), 2e-7);
                }
            }
        }

        // A contiguous slice ending at the final row must match explicit IDs.
        constexpr std::array<std::size_t, 6> consecutive{25, 26, 27, 28, 29, 30};
        auto implicit = data;
        auto explicit_ids = data;
        rope::rotate_inplace(cache, {6, heads, layout, 25}, implicit);
        rope::rotate_inplace(cache, {6, heads, layout, 0, consecutive}, explicit_ids);
        CHECK(implicit == explicit_ids);
        constexpr std::array<std::size_t, 6> zeros{};
        rope::rotate_inplace(cache, {6, heads, layout, 0, zeros}, explicit_ids);
        CHECK(implicit == explicit_ids);
    }
}
