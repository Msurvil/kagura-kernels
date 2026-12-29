#include "check.hpp"
#include "ocs/split.hpp"

#include <cstring>

namespace test {

void compare(std::mt19937& rng, std::size_t k, std::size_t b, ocs::Packing format) {
    constexpr std::size_t n = 5;
    const auto d = k + b;
    std::vector<std::uint32_t> selected(k);
    for (std::size_t j = 0; j < k; ++j) selected[j] = static_cast<std::uint32_t>(j * d / k);
    const ocs::Channels channels(d, selected);
    auto w = test::values(rng, n * d);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            auto& v = w[i * d + selected[j]];
            if (i == 0) v *= 0x1p-15f;
            if (i == 1) v *= 65504.f;
            if (i == 2) v = j % 2 ? -0.f : 0.f;
            if (i == 3 && format.outlier == ocs::OutlierFormat::bf16) v *= 0x1p-126f;
        }
    }
    const auto p = ocs::repack({w, n, d}, channels, format);
    const auto a = test::values(rng, k), x = test::values(rng, b);
    std::vector<float> scalar(n), automatic(n), simd(n);
    ocs::split_gemv(p, a, x, scalar, ocs::Kernel::scalar);
    ocs::split_gemv(p, a, x, automatic);
    CHECK(std::memcmp(scalar.data(), automatic.data(), n * sizeof(float)) == 0);
    if (ocs::avx2_available()) {
        ocs::split_gemv(p, a, x, simd, ocs::Kernel::avx2);
        CHECK(std::memcmp(scalar.data(), simd.data(), n * sizeof(float)) == 0);
    }
}

} // namespace test

int main() {
    std::mt19937 rng(1989);
    for (auto hi : {ocs::OutlierFormat::fp16, ocs::OutlierFormat::bf16}) {
        for (auto lo : {ocs::BulkFormat::q4, ocs::BulkFormat::q2}) {
            for (std::size_t k = 0; k <= 17; ++k)
                for (std::size_t b = 0; b <= 65; ++b)
                    if (k + b) test::compare(rng, k, b, {hi, lo});
            for (std::size_t k : {26, 52, 77, 103}) test::compare(rng, k, 5120 - k, {hi, lo});
        }
    }
}
