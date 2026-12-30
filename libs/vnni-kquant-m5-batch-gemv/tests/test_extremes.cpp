#include "test.hpp"
#include <algorithm>

int main() {
    kquant::Engine engine;
    test::formats([&]<class W> {
        sample::Data<W> d({3, 256, 5});
        for (unsigned code : {0u, sample::levels<W> - 1}) {
            std::array<std::uint8_t, 256> codes;
            codes.fill(std::uint8_t(code));
            for (auto& w : d.weights) {
                CHECK(kquant::pack_codes(w, codes));
                w.scale = 1;
                if constexpr (std::same_as<W, kquant::SB6>)
                    std::fill_n(w.scales, 8, -128);
                else {
                    std::fill_n(w.scales, 8, 255);
                    std::fill_n(w.mins, 8, 255);
                    w.min_scale = 1;
                }
            }
            constexpr int values[5]{-128, 127, 0, -1, 1};
            for (std::size_t i = 0; i < d.q.size(); ++i) {
                auto& q = d.q[i];
                std::fill_n(q.qs, 32, std::int8_t(values[i / 8]));
                q.scale = 1;
                q.sum_q = 32 * values[i / 8];
            }
            test::backends([&](auto b) {
                d.run(engine, b);
                const int weight = std::same_as<W, kquant::SB6>
                    ? (int(code) - 32) * -128 : (int(code) - 1) * 255;
                for (std::size_t i = 0; i < d.result.size(); ++i)
                    CHECK(d.result[i] == float(256 * values[i % 5] * weight));
            });
        }
    });
}
