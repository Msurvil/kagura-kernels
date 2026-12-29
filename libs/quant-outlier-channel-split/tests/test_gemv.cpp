#include "check.hpp"
#include "ocs/split.hpp"

#include <array>

int main() {
    constexpr std::array w{7.f, 100.f, -8.f, 0.f, -2.f,
                           -8.f, 1.f,   0.f, 7.f, -1.f};
    constexpr std::array x{1.f, 2.f, 3.f, 4.f, 5.f};
    const ocs::Channels map(5, std::array{1u});
    const auto packed = ocs::repack({w, 2, 5}, map);
    std::array<float, 1> out{};
    std::array<float, 4> bulk{};
    std::array<float, 2> y{};
    ocs::split_channels(map, x, out, bulk);
    ocs::split_gemv(packed, out, bulk, y);
    CHECK(y[0] == 173 && y[1] == 17);

    std::mt19937 rng(911);
    constexpr std::size_t n = 17, d = 121;
    const auto weights = test::values(rng, n * d);
    const auto input = test::values(rng, d);
    const ocs::MatrixView matrix{weights, n, d};
    for (double pct : {0.0, 20.0, 100.0}) {
        const auto indices = ocs::detect_channels(matrix, {.top_pct = pct});
        std::vector<float> a(indices.outlier_indices().size()), b(indices.bulk_indices().size());
        ocs::split_channels(indices, input, a, b);
        for (auto hi : {ocs::OutlierFormat::fp16, ocs::OutlierFormat::bf16}) {
            for (auto lo : {ocs::BulkFormat::q4, ocs::BulkFormat::q2}) {
                const auto p = ocs::repack(matrix, indices, {hi, lo});
                std::vector<float> reconstructed(n * d), output(n);
                ocs::unpack(p, reconstructed);
                ocs::split_gemv(p, a, b, output, ocs::Kernel::scalar);
                for (std::size_t i = 0; i < n; ++i) {
                    double dot = 0, magnitude = 0;
                    for (std::size_t j = 0; j < d; ++j) {
                        const double term = static_cast<double>(reconstructed[i * d + j]) * input[j];
                        dot += term;
                        magnitude += std::abs(term);
                    }
                    CHECK(test::near(output[i], dot, 2e-6 * magnitude));
                }
            }
        }
    }
}
