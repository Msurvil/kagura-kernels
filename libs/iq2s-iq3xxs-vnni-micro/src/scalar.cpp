#include "engine.hpp"

namespace iq::detail {
namespace {

struct Scalar {
    using Sum = int;
    struct Group {
        std::int8_t weights[32];
        Multipliers scale;
    };

    template<class Traits>
    static Group unpack(const typename Traits::Block& block, unsigned g) noexcept {
        const unsigned meta = Traits::metadata(block, g);
        Group group;
        group.scale = Traits::multipliers(meta);
        for (unsigned j = 0; j < 4; ++j) {
            const auto octet = Traits::lookup(block, g, j, meta);
            const auto& signs = sign_table[octet.mask];
            for (unsigned i = 0; i < 8; ++i) {
                const int magnitude = int((octet.magnitudes >> (8 * i)) & 255);
                group.weights[8 * j + i] = static_cast<std::int8_t>(magnitude * signs[i]);
            }
        }
        return group;
    }

    static const std::int8_t* load(const std::int8_t* x) noexcept { return x; }

    static void add(Sum& sum, const Group& group, const std::int8_t* x) noexcept {
        int low = 0, high = 0;
        for (unsigned i = 0; i < 16; ++i) {
            low += group.weights[i] * x[i];
            high += group.weights[i + 16] * x[i + 16];
        }
        sum += low * group.scale.low + high * group.scale.high;
    }

    static int reduce(Sum sum) noexcept { return sum; }
};

} // namespace

void scalar(const MatrixView& w, const BlockQ8K* x, float* y, unsigned m, RowMode mode) noexcept {
    run<Scalar>(w, x, y, m, mode);
}

} // namespace iq::detail
