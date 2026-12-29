#include "check.hpp"

int main() {
    for (const auto d : {2u, 14u, 32u, 34u, 126u, 128u, 258u}) {
        for (const bool scaled : {false, true}) {
            const rope::Cache cache({d, 500000, 61, 257, rope::Scaling::yarn, 32, 1, scaled});
            const double gain = scaled ? 1.0 + 0.1 * std::log(257.0 / 61.0) : 1.0;
            NEAR(cache.amplitude(), gain, 1e-15);
            CHECK(cache.table_bytes() == 257 * 2 * ((d / 2 + 15) / 16) * 64);
            for (std::size_t p = 0; p < 257; ++p) {
                const auto row = cache.row(p);
                CHECK(row.cos.size() == d / 2 && row.sin.size() == d / 2);
                CHECK(reinterpret_cast<std::uintptr_t>(row.cos.data()) % 64 == 0);
                CHECK(reinterpret_cast<std::uintptr_t>(row.sin.data()) % 64 == 0);
                for (std::size_t i = 0; i < d / 2; ++i) {
                    const double phase = static_cast<double>(p) * cache.frequencies()[i];
                    CHECK(row.cos[i] == static_cast<float>(gain * std::cos(phase)));
                    CHECK(row.sin[i] == static_cast<float>(gain * std::sin(phase)));
                }
            }
        }
    }
}
