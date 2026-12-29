#include "check.hpp"
#include "pe_tile/gemv.hpp"

#include <cstdint>
#include <vector>

int main() {
    std::uint32_t state = 17;
    const auto value = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };

    for (const auto kernel : {&pe_tile::gemv_scalar, pe_tile::select_gemv()}) {
        kernel(nullptr, nullptr, nullptr, 0, 10);
        float zero[] = {1.0f, 1.0f};
        kernel(nullptr, nullptr, zero, 2, 0);
        CHECK(zero[0] == 0.0f && zero[1] == 0.0f);
        for (std::size_t rows : {1, 2, 3, 4, 5, 17, 32, 35}) {
            for (std::size_t cols : {1, 7, 8, 9, 15, 31, 64, 127, 256, 509}) {
                std::vector<float> matrix(1 + rows * cols);
                std::vector<float> vector(1 + cols);
                std::vector<float> result(rows + 2, -999.0f);
                for (auto& v : matrix) {
                    v = value();
                }
                for (auto& v : vector) {
                    v = value();
                }
                const auto* a = matrix.data() + 1;
                const auto* x = vector.data() + 1;
                kernel(a, x, result.data() + 1, rows, cols);
                CHECK(result.front() == -999.0f && result.back() == -999.0f);
                for (std::size_t i = 0; i < rows; ++i) {
                    double ref = 0.0;
                    double magnitude = 0.0;
                    for (std::size_t j = 0; j < cols; ++j) {
                        const double product = static_cast<double>(a[i * cols + j]) * x[j];
                        ref += product;
                        magnitude += std::abs(product);
                    }
                    CHECK(test::close(result[i + 1], ref, 2e-6 * (1.0 + magnitude)));
                }
            }
        }
    }
}
