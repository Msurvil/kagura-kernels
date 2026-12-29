#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace muon {

enum class Backend { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

struct Options {
    float learning_rate = 0.02f;
    float momentum = 0.95f;
    float weight_decay = 0.0f;
    float epsilon = 1.0e-7f;
};

// One workspace services any number of dense, row-major matrices of this shape,
// one operation at a time. All spans must have exactly the indicated size.
class Workspace {
public:
    Workspace(std::size_t rows, std::size_t cols, Backend backend = Backend::automatic);
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept {
        return arena_.size() * sizeof(float);
    }

    // [rows,inner] times [inner,cols]. Output must be disjoint from the inputs.
    void gemm(std::span<const float> left, std::span<const float> right,
              std::span<float> output, std::size_t inner);

    // XX^T for rows <= cols, X^T X otherwise. Output is disjoint and square.
    void gram(std::span<const float> input, std::span<float> output);

    // Normalize and apply five quintic iterations. In-place use is supported.
    void orthogonalize(std::span<const float> input, std::span<float> output,
                       float epsilon = 1.0e-7f);

    // All three spans must be disjoint. Initialize velocity to zero before step 1.
    void step(std::span<float> weights, std::span<const float> gradient,
              std::span<float> velocity, const Options& options = {});

private:
    std::size_t rows_;
    std::size_t cols_;
    Backend backend_;
    std::vector<float> arena_;
};

} // namespace muon
