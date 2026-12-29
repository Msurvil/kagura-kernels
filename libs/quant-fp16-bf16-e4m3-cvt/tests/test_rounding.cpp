#include "check.hpp"

namespace {

using fp_cvt::format;
using fp_cvt::storage_t;

// All positive midpoints here are exactly representable as binary32, even
// halfway to the next binade past the last finite number.
template<format F>
void midpoints(unsigned max_finite, double next_binade) {
    std::vector<float> inputs;
    std::vector<storage_t<F>> expected;
    const auto end = F == format::e4m3 ? max_finite : max_finite + 1;
    for (unsigned lo = 0; lo < end; ++lo) {
        const double x = fp_cvt::convert_one<format::fp32, F>(static_cast<storage_t<F>>(lo));
        const double y = lo == max_finite ? next_binade :
            fp_cvt::convert_one<format::fp32, F>(static_cast<storage_t<F>>(lo + 1));
        const auto mid = test::bits(static_cast<float>((x + y) * 0.5));
        for (unsigned sign : {0u, 1u}) {
            for (unsigned j = 0; j < 3; ++j) {
                inputs.push_back(test::as_float((sign << 31) | (mid - 1 + j)));
                const unsigned rounded = j == 0 ? lo : j == 2 ? lo + 1 : lo + (lo & 1);
                expected.push_back(static_cast<storage_t<F>>(
                    rounded | (sign << (sizeof(storage_t<F>) * 8 - 1))));
            }
        }
    }
    std::vector<storage_t<F>> actual(inputs.size());
    for (auto path : {fp_cvt::backend::scalar, test::fast_path()}) {
        CHECK(fp_cvt::convert<F, format::fp32>(inputs.data(), actual.data(), inputs.size(), path));
        CHECK(actual == expected);
    }
}

} // namespace

int main() {
    ::midpoints<format::fp16>(0x7bff, 0x1p16);
    ::midpoints<format::bf16>(0x7f7f, 0x1p128);
    ::midpoints<format::e4m3>(0x7e, 0);
    ::midpoints<format::e5m2>(0x7b, 0x1p16);
}
