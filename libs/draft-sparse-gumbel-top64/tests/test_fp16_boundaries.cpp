#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

using namespace draft_sparse_gumbel_top64;

static_assert(float_to_fp16(1.0F) == 0x3c00U);
static_assert(fp16_to_float(0x3c00U) == 1.0F);

int main() {
    require_test(float_to_fp16(1.0F) == 0x3c00U, "FP16 one");
    require_test(float_to_fp16(0.0F) == 0x0000U, "FP16 zero");
    require_test(float_to_fp16(-0.0F) == 0x8000U, "FP16 negative zero");
    require_test(float_to_fp16(65504.0F) == 0x7bffU, "FP16 max finite");
    require_test(std::abs(fp16_to_float(0x3555U) - 0.33325195F) < 1.0e-5F,
                 "FP16 decode");
    for (std::uint16_t bits : {0x0001U, 0x03ffU, 0x0400U, 0x7bffU, 0x8001U}) {
        const float value = fp16_to_float(bits);
        require_test(float_to_fp16(value) == bits, "FP16 subnormal or normal round-trip");
    }
    return 0;
}
