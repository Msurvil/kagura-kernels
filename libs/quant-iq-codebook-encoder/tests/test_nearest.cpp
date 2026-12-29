#include "support.hpp"
#include "search.hpp"

#include <limits>

namespace test {

double error(const float* x, const float* w, double scale, const iq::vector8& lanes) {
    double sse = 0;
    for (unsigned k = 0; k < 8; ++k) {
        const double delta = x[k] - scale * lanes[k];
        sse += w[k] * delta * delta;
    }
    return sse;
}

template<iq::format F>
void compare_exhaustive() {
    test::random_stream stream;
    const auto scalar = iq::detail::select(F, iq::backend::scalar);
    const auto automatic = iq::detail::select(F, iq::backend::automatic);
    for (unsigned trial = 0; trial < 256; ++trial) {
        float x[8], w[8];
        for (unsigned k = 0; k < 8; ++k) {
            x[k] = trial < 4 ? 1.0f : 2 * stream.centered();
            w[k] = trial == 0 ? 0.0f : trial < 8 ? 1.0f : float(stream.next() % 53);
        }
        const double scale = trial < 4 ? trial * 0.5 : (stream.next() % 128) / 64.0;
        const auto found = iq::detail::nearest<F>(x, w, scale, scalar);
        const auto fast = iq::detail::nearest<F>(x, w, scale, automatic);
        CHECK(found.index == fast.index && found.signs == fast.signs);
        double optimum = std::numeric_limits<double>::infinity();
        for (unsigned s = 0; s < (F == iq::format::ternary ? 2u : 16u); ++s) {
            for (unsigned i = 0; i < 256; ++i) {
                const auto v = iq::codeword(F, static_cast<std::uint8_t>(i),
                                            static_cast<std::uint8_t>(s));
                const double loss = test::error(x, w, scale, v);
                if (loss < optimum) {
                    optimum = loss;
                }
            }
        }
        const auto chosen = iq::codeword(F, found.index, found.signs);
        CHECK(test::error(x, w, scale, chosen) == optimum);
    }
}

} // namespace test

int main() {
    test::compare_exhaustive<iq::format::ternary>();
    test::compare_exhaustive<iq::format::quaternary>();
}
