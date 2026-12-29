#include "check.hpp"

int main() {
    std::uint32_t state = 0x6f5d34abu;
    test::each_format([&]<fp_cvt::format From> {
        std::vector<fp_cvt::storage_t<From>> input(262147);
        for (std::size_t i = 0; i < input.size(); ++i) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if constexpr (From == fp_cvt::format::fp32) {
                // Mix unrestricted encodings with exponents near FP8 and FP16 limits.
                const auto focused = (state & 0x807fffffu) | ((100 + state % 50) << 23);
                input[i] = test::as_float(i % 2 ? state : focused);
            } else {
                input[i] = static_cast<fp_cvt::storage_t<From>>(state);
            }
        }
        test::all_targets<From>(input.data(), input.size());
    });
}
