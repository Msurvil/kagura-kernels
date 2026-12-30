#include "test.hpp"
#include <algorithm>

int main() {
    kquant::Engine engine;
    test::formats([&]<class W> {
        sample::Data<W> d({1, 256, 1});
        auto& w = d.weights[0];
        w.scale = .125f;
        if constexpr (!std::same_as<W, kquant::SB6>) w.min_scale = .25f;
        std::array<std::uint8_t, 256> c;
        for (unsigned j = 0; j < 256; ++j) c[j] = std::uint8_t((j * 13 + 17) % sample::levels<W>);
        CHECK(kquant::pack_codes(w, c));
        std::fill(d.input.begin(), d.input.end(), 0.f);
        std::fill(d.q.begin(), d.q.end(), kquant::Q8_1{});
        for (unsigned j = 0; j < 256; ++j) {
            const auto g = j / 32;
            d.input[j] = 1;
            d.q[g].qs[j % 32] = 1;
            d.q[g].scale = 1;
            d.q[g].sum_q = 1;
            double expected;
            if constexpr (std::same_as<W, kquant::SB6>) expected = (c[j] - 32) * .125 * w.scales[g];
            else expected = c[j] * .125 * w.scales[g] - .25 * w.mins[g];
            std::array<double, 1> gold;
            kquant::float_reference<W, double>(d.shape, d.weights, d.input, gold);
            CHECK(gold[0] == expected);
            kquant::float_reference<W, float>(d.shape, d.weights, d.input, d.result);
            CHECK(d.result[0] == expected);
            test::backends([&](auto b) {
                d.run(engine, b);
                CHECK(d.result[0] == expected);
            });
            d.input[j] = 0;
            d.q[g] = {};
        }
    });
}
