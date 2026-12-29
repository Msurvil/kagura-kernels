#include "check.hpp"
#include "prompt_skip/estimate.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ps = prompt_skip;

int main() {
    using Mask = std::array<std::uint8_t, 4>;
    const ps::CostModel model{{10, 40}, {20, 10}, 3};
    // Four queries use 1+2+3+4 pairs. Queries 0 and 3 use 1+4.
    auto total = ps::estimate(Mask{1, 0, 0, 1}, model);
    CHECK(total.dense.flops == 120 && total.gated.flops == 65);
    CHECK(total.dense.weight_bytes == 80 && total.gated.weight_bytes == 60);
    CHECK(std::abs(total.flop_reduction_pct() - 100.0 * 55 / 120) < 1e-13);
    CHECK(total.weight_reduction_pct() == 25.0);
    CHECK(ps::estimate(Mask{0, 0, 1, 1}, model).gated.flops == 71);
    const auto dense = ps::estimate(Mask{1, 1, 1, 1}, model);
    total += dense;
    CHECK(total.dense.flops == 240 && total.gated.flops == 185);
    CHECK(total.weight_reduction_pct() == 12.5);
    CHECK(dense.flop_reduction_pct() == 0.0);
    CHECK(ps::estimate({}, {}).weight_reduction_pct() == 0.0);
    CHECK(ps::estimate({}, model).gated.weight_bytes == 40);
    const auto shared = ps::estimate(Mask{1, 0, 0, 1}, {{0, 100}, {2, 0}, 0});
    CHECK(shared.flop_reduction_pct() == 50.0);
    CHECK(shared.weight_reduction_pct() == 0.0);

    const std::vector<std::uint8_t> long_prompt(65536, 1);
    CHECK(ps::estimate(long_prompt, {{}, {}, 4}).dense.flops == 8590065664ULL);
    CHECK_THROWS(std::invalid_argument, ps::estimate(Mask{1, 2, 0, 0}, {}));
    constexpr auto max_count = std::numeric_limits<std::uint64_t>::max();
    const Mask mask{1, 1, 0, 0};
    CHECK_THROWS(std::overflow_error, ps::estimate(mask, {{}, {0, max_count}, 0}));
    CHECK_THROWS(std::overflow_error, ps::estimate(mask, {{}, {}, max_count}));
    CHECK_THROWS(std::overflow_error, ps::estimate(mask, {{max_count, 0}, {1, 0}, 0}));
    auto full = ps::estimate(mask, {{0, max_count}, {}, 0});
    CHECK_THROWS(std::overflow_error, full += total);
    CHECK(full.dense.flops == 0 && full.gated.weight_bytes == max_count);
    const auto precise = ps::estimate(mask, {{max_count - 4, 0}, {1, 0}, 0});
    CHECK(precise.flop_reduction_pct() > 0.0);
}
