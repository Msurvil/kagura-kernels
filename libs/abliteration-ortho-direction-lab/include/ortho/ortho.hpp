#pragma once

#include <cstddef>
#include <iosfwd>
#include <span>
#include <vector>

namespace ortho {

// Dense row-major doubles. Element and row indices must be in range.
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols);
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    double& operator()(std::size_t i, std::size_t j) { return data_[i * cols_ + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data_[i * cols_ + j]; }
    std::span<double> row(std::size_t i) {
        return std::span<double>(data_).subspan(i * cols_, cols_);
    }
    std::span<const double> row(std::size_t i) const {
        return std::span<const double>(data_).subspan(i * cols_, cols_);
    }
    std::span<double> data() noexcept { return data_; }
    std::span<const double> data() const noexcept { return data_; }

private:
    std::size_t rows_, cols_;
    std::vector<double> data_;
};

// One matrix per stream, dimensions followed by row-major finite numbers.
Matrix read_matrix(std::istream& input);
void write_matrix(std::ostream& output, const Matrix& matrix);

enum class Direction { MeanDiff, Whitened, PCA };

struct AnalysisOptions {
    Direction method = Direction::MeanDiff;
    double ridge = 1e-6;
    std::size_t components = 1;
    double max_mean_cosine = 1.0;
    double min_snr = 0.0;
};

struct LayerAnalysis {
    std::vector<double> mean_diff;
    std::vector<double> direction;
    double mean_cosine;
    double snr;
    bool selected;
};

LayerAnalysis analyze_layer(const Matrix& positive, const Matrix& negative,
                            const AnalysisOptions& options = {});

// Input directions and output orthonormal basis vectors are columns.
Matrix orthonormalize(const Matrix& candidates, double relative_tolerance = 1e-12);

enum class Backend { Auto, Scalar, AVX2 };
enum class Side { Right, Left };
bool avx2_available() noexcept;
Backend resolve_backend(Backend requested = Backend::Auto);

struct LoRA {
    Matrix A;
    Matrix B;
};

struct Metrics {
    double preserved_energy_ratio;
    double residual_alignment;
};

struct Projection {
    Matrix weights;
    Metrics metrics;
    LoRA adapter;
};

// Right uses W(I - UU^T), left uses (I - UU^T)W. The basis must be orthonormal.
LoRA export_lora(const Matrix& weights, const Matrix& basis,
                 Side side = Side::Right, Backend backend = Backend::Auto);
Matrix apply_lora(const Matrix& weights, const LoRA& adapter,
                  Backend backend = Backend::Auto, double scale = 1.0);
Projection project(const Matrix& weights, const Matrix& basis,
                   Side side = Side::Right, Backend backend = Backend::Auto);
Metrics project_in_place(Matrix& weights, const Matrix& basis,
                         Side side = Side::Right, Backend backend = Backend::Auto);

} // namespace ortho
