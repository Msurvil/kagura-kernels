#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lora_svd {

/** Row-major dense matrix used by the zero-dependency implementation. */
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols, double value = 0.0);

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    double* data() noexcept { return values_.data(); }
    const double* data() const noexcept { return values_.data(); }
    double& operator()(std::size_t row, std::size_t col) noexcept { return values_[row * cols_ + col]; }
    double operator()(std::size_t row, std::size_t col) const noexcept { return values_[row * cols_ + col]; }
    void fill(double value);

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> values_;
};

enum class GemmBackend { Auto, Scalar, AVX2 };

bool cpu_supports_avx2_fma() noexcept;
Matrix gemm(const Matrix& a, const Matrix& b, GemmBackend backend = GemmBackend::Auto);
Matrix gemm_transpose_a(const Matrix& a, const Matrix& b, GemmBackend backend = GemmBackend::Auto);

struct QRResult {
    Matrix q;
    Matrix r;
};
QRResult modified_gram_schmidt_qr(const Matrix& a);

struct EigenResult {
    std::vector<double> values;
    Matrix vectors;
};
EigenResult symmetric_jacobi_eigen(const Matrix& symmetric, double tolerance = 1e-12,
                                   std::size_t max_sweeps = 0);

struct RandomizedSVDOptions {
    std::size_t rank = 0;
    std::size_t oversample = 8;
    std::size_t power_iterations = 2;
    std::uint64_t seed = 0x4d595df4d0f33173ULL;
    GemmBackend backend = GemmBackend::Auto;
};

struct RandomizedSVDResult {
    Matrix u;
    std::vector<double> singular_values;
    Matrix vt;
    std::size_t requested_rank = 0;
    std::size_t effective_rank = 0;
};
RandomizedSVDResult randomized_svd(const Matrix& a, const RandomizedSVDOptions& options);

inline double frobenius_norm_squared(const Matrix& matrix) {
    double sum = 0.0;
    for (std::size_t i = 0; i < matrix.rows() * matrix.cols(); ++i) {
        sum += matrix.data()[i] * matrix.data()[i];
    }
    return sum;
}

struct LayerSpectrum {
    std::string name;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> singular_values;
};

inline constexpr std::size_t kRankChoices[] = {0, 8, 16, 32, 64};
inline constexpr std::size_t kRankChoiceCount = 5;

struct AllocationResult {
    std::vector<std::size_t> ranks;
    std::size_t total_parameters = 0;
    std::size_t budget = 0;
    double total_error = 0.0;
    bool optimal = true;
};

struct BaselineResult {
    AllocationResult uniform;
    AllocationResult greedy;
};

AllocationResult optimize_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                          std::size_t parameter_budget);
AllocationResult uniform_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                         std::size_t parameter_budget);
AllocationResult greedy_rank_allocation(const std::vector<LayerSpectrum>& layers,
                                        std::size_t parameter_budget);
BaselineResult compare_rank_allocators(const std::vector<LayerSpectrum>& layers,
                                       std::size_t parameter_budget);

std::string allocation_report_json(const std::vector<LayerSpectrum>& layers,
                                   const AllocationResult& optimal,
                                   const BaselineResult* baselines = nullptr);
std::string allocation_report_csv(const std::vector<LayerSpectrum>& layers,
                                  const AllocationResult& optimal);

}  // namespace lora_svd
