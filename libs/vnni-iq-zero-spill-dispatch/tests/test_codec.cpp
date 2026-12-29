#include "test_support.hpp"

using namespace vnni_iq;

int main() {
    constexpr int a[]{-1, 1, 0, 0, -1, 1, -1, 1};
    constexpr int b[]{0, 0, -1, 1, -1, 1, 1, -1};
    constexpr int two[]{-3, -1, 1, 3};
    constexpr int three[]{-11, -6, -3, -1, 1, 3, 6, 11};
    for (auto f : formats) {
        const auto k = block_columns(f);
        test::Data d(f, 1, 1, k);
        CHECK(d.weights.size() * 8 == k * (f == Format::iq2 ? 2 : 3) /
                                           (f == Format::iq1_5 ? 2 : 1));
        for (unsigned i = 0; i < d.indices.size(); ++i)
            d.indices[i] = static_cast<std::uint8_t>(i / 32);
        d.repack();
        for (unsigned i = 0; i < 32; ++i) {
            if (f == Format::iq2) CHECK(d.weights[i] == 0xe4);
            else {
                CHECK(d.weights[i] == 0x88);
                CHECK(d.weights[i + 32] == 0xda);
                CHECK(d.weights[i + 64] == 0xec);
            }
        }
        // Test every codebook entry and both members of every pair.
        std::fill(d.acts.begin(), d.acts.end(), 0);
        for (unsigned c = 0; c < k; ++c) {
            d.acts[c] = 255;
            const int expected = f == Format::iq2 ? two[c / 32] :
                                 f == Format::iq3 ? three[c / 32] :
                                 (c % 64 < 32 ? a : b)[c / 64];
            CHECK(gemv(f, d.problem()) == Status::ok);
            CHECK(d.result[0] == 255 * expected);
            d.acts[c] = 0;
        }
        // Accumulate directly from unpacked indices, including both sides
        // of the IQ1.5 shared-index boundary and unaligned activation rows.
        for (unsigned tail : {1u, 31u, 32u, 33u, 63u, 64u, 79u}) {
            test::Data partial(f, 7, 8, k + tail);
            std::vector<std::int32_t> expected(partial.result.size());
            const auto stride = partial.indices.size() / partial.rows;
            for (std::size_t r = 0; r < partial.rows; ++r) {
                for (unsigned c = 0; c < partial.columns; ++c) {
                    const bool pair = f == Format::iq1_5;
                    const auto index = pair ? c / 64 * 32 + c % 32 : c;
                    const auto code = partial.indices[r * stride + index];
                    const int weight = pair ? (c % 64 < 32 ? a : b)[code] :
                                       (f == Format::iq2 ? two : three)[code];
                    for (std::size_t t = 0; t < partial.tokens; ++t)
                        expected[r * partial.tokens + t] +=
                            weight * partial.acts[t * partial.columns + c];
                }
            }
            CHECK(partial.reference() == expected);
            CHECK(gemv(f, partial.problem()) == Status::ok);
            CHECK(partial.result == expected);
        }
        const auto before = d.weights;
        d.indices.back() = f == Format::iq2 ? 4 : 8;
        CHECK(pack(f, 1, k, d.indices, d.weights) == Status::invalid_index);
        CHECK(d.weights == before);
    }
}
