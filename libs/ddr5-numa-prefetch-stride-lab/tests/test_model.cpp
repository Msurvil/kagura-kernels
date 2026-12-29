#include "check.hpp"
#include "ddr5/tuner.hpp"

#include <limits>
#include <stdexcept>

using namespace ddr5;

int main() {
    constexpr CacheModel c;
    const auto hot = estimate(c, 4096, 32 * 1024);
    CHECK(hot.mlp_lines == 62.5);
    CHECK(hot.initial == Prefetch{});
    CHECK((estimate(c, 4096, c.l2_bytes).initial == Prefetch{Hint::T0, 16}));
    CHECK((estimate(c, 4096, c.l2_bytes + 1).initial == Prefetch{Hint::T1, 32}));
    CHECK((estimate(c, 4096, c.l3_bytes).initial == Prefetch{Hint::T1, 32}));
    CHECK((estimate(c, 4096, c.l3_bytes + 1).initial == Prefetch{Hint::NTA, 64}));
    CHECK(estimate(c, 64, c.l3_bytes + 1).initial == Prefetch{});
    CHECK(estimate(c, 11 * 64, c.l3_bytes).initial.distance_lines == 8);

    auto model = c;
    model.dram_bw_gbps = 6;
    CHECK(estimate(model, 4096, c.l3_bytes + 1).initial.distance_lines == 8);
    model.dram_latency_ns = 40;
    CHECK(estimate(model, 4096, c.l3_bytes + 1).initial.distance_lines == 4);
    expect_throw<std::invalid_argument>([&] { estimate(c, 0, 1); });
    expect_throw<std::invalid_argument>([&] { estimate(c, 1, 0); });
    model.l3_bytes = c.l2_bytes - 1;
    expect_throw<std::invalid_argument>([&] { estimate(model, 4096, 1); });
    for (auto value : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::max()}) {
        model = c;
        model.dram_bw_gbps = value;
        expect_throw<std::invalid_argument>([&] { estimate(model, 4096, 1); });
        model = c;
        model.dram_latency_ns = value;
        expect_throw<std::invalid_argument>([&] { estimate(model, 4096, 1); });
    }
}
