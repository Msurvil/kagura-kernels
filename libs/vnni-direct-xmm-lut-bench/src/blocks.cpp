#include "xmm_lut/blocks.hpp"

namespace xmm_lut {
namespace {

constexpr Lanes decode(unsigned key) {
    // Two bits describe each adjacent pair. In the larger table three
    // extension bits select pairs with exactly one nonzero lane.
    constexpr std::int8_t pairs[8][2] = {
        {0, 0}, {1, 1}, {-1, -1}, {1, -1},
        {1, 0}, {-1, 0}, {0, 1}, {0, -1}
    };
    Lanes lanes{};
    for (unsigned p = 0; p < 4; ++p) {
        const unsigned extended = (key >> (8 + p)) & 1u;
        const unsigned symbol = ((key >> (2 * p)) & 3u) + 4 * extended;
        lanes[2 * p] = pairs[symbol][p & 1u];
        lanes[2 * p + 1] = pairs[symbol][1 - (p & 1u)];
    }
    return lanes;
}

template<std::size_t N>
constexpr Codebook<N> make_table() {
    Codebook<N> table{};
    for (unsigned i = 0; i < N; ++i) {
        table.entries[i].payload = std::bit_cast<double>(decode(i));
    }
    return table;
}

} // namespace

constinit const Codebook<256> lut256 = make_table<256>();
constinit const Codebook<2048> lut2048 = make_table<2048>();

} // namespace xmm_lut
