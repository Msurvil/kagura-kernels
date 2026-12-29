#include "train_ortho/ortho_subspace.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>

namespace {

double elapsed_ms(const std::chrono::steady_clock::time_point start,
                  const std::chrono::steady_clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

}  // namespace

int main() {
    constexpr std::size_t dimension = 4096;
    constexpr std::size_t positive_count = 8;
    constexpr std::size_t negative_count = 8;
    constexpr std::size_t weight_rows = 256;
    constexpr std::size_t iterations = 16;
    train_ortho::Matrix positive(positive_count, dimension);
    train_ortho::Matrix negative(negative_count, dimension);
    for (std::size_t row = 0; row < positive.rows(); ++row) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            const double x = static_cast<double>((row + 1) * (coordinate + 3));
            positive(row, coordinate) = std::sin(x * 0.00071) + 0.002 * static_cast<double>(row);
            negative(row, coordinate) = std::cos(x * 0.00053) - 0.001 * static_cast<double>(row);
        }
    }
    train_ortho::Matrix weights(weight_rows, dimension);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights.data()[i] = std::sin(static_cast<double>(i % 997) * 0.013);
    }

    std::cout << "D=" << dimension << " samples=" << (positive_count + negative_count)
              << " weight_rows=" << weight_rows << '\n';
    std::cout << "k,extract_ms,extract_gflops,project_ms,project_gflops\n";
    double checksum = 0.0;
    for (std::size_t rank = 1; rank <= iterations; ++rank) {
        train_ortho::ExtractionOptions options;
        options.max_rank = rank;
        options.max_iterations = 16;
        options.tolerance = 1.0e-8;
        const auto extraction_start = std::chrono::steady_clock::now();
        const auto result = train_ortho::extract_contrastive_subspace(positive, negative, options);
        const auto extraction_finish = std::chrono::steady_clock::now();
        const double extraction_ms = elapsed_ms(extraction_start, extraction_finish);

        const auto projection_start = std::chrono::steady_clock::now();
        const auto projected = train_ortho::project_columns(weights, result.basis);
        const auto projection_finish = std::chrono::steady_clock::now();
        const double projection_ms = elapsed_ms(projection_start, projection_finish);
        checksum += projected.data()[rank % projected.size()];

        const double extraction_flops = 2.0 * static_cast<double>(positive_count + negative_count) *
            static_cast<double>(dimension) * 16.0 * static_cast<double>(rank);
        const double projection_flops = 4.0 * static_cast<double>(weight_rows) *
            static_cast<double>(dimension) * static_cast<double>(result.basis.cols());
        const double extraction_gflops = extraction_ms > 0.0 ? extraction_flops / (extraction_ms * 1.0e6) : 0.0;
        const double projection_gflops = projection_ms > 0.0 ? projection_flops / (projection_ms * 1.0e6) : 0.0;
        std::cout << std::fixed << std::setprecision(3) << rank << ',' << extraction_ms << ','
                  << extraction_gflops << ',' << projection_ms << ',' << projection_gflops << '\n';
    }
    std::cout << "checksum=" << std::setprecision(17) << checksum << '\n';
    return std::isfinite(checksum) ? 0 : 1;
}
