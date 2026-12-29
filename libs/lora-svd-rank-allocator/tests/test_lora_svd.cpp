#include "lora_svd/lora_svd.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
    }
}

lora_svd::Matrix make_matrix(std::size_t rows, std::size_t cols) {
    lora_svd::Matrix matrix(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            matrix(i, j) = std::sin(0.17 * static_cast<double>(i + 1)) +
                           std::cos(0.11 * static_cast<double>(j + 2)) +
                           0.01 * static_cast<double>((i * 7 + j * 3) % 11);
        }
    }
    return matrix;
}

void singular_value_recovery() {
    lora_svd::Matrix matrix(8, 6, 0.0);
    const double expected[] = {11.0, 8.0, 5.0, 3.0, 1.5, 0.25};
    for (std::size_t i = 0; i < 6; ++i) matrix(i, i) = expected[i];
    lora_svd::RandomizedSVDOptions options;
    options.rank = 6;
    options.oversample = 4;
    options.power_iterations = 2;
    options.seed = 17;
    const auto result = lora_svd::randomized_svd(matrix, options);
    const auto reference_gram = lora_svd::gemm_transpose_a(matrix, matrix, lora_svd::GemmBackend::Scalar);
    const auto reference = lora_svd::symmetric_jacobi_eigen(reference_gram);
    require(result.effective_rank == 6, "unexpected effective SVD rank");
    for (std::size_t i = 0; i < 6; ++i) {
        const double reference_sigma = std::sqrt(std::max(0.0, reference.values[i]));
        require_near(result.singular_values[i], expected[i], 1e-4, "singular value recovery failed");
        require_near(result.singular_values[i], reference_sigma, 1e-4, "SVD differs from Jacobi reference");
    }
}

void qr_orthogonality() {
    const auto matrix = make_matrix(24, 7);
    const auto qr = lora_svd::modified_gram_schmidt_qr(matrix);
    const auto gram = lora_svd::gemm_transpose_a(qr.q, qr.q, lora_svd::GemmBackend::Scalar);
    double error = 0.0;
    for (std::size_t i = 0; i < gram.rows(); ++i) {
        for (std::size_t j = 0; j < gram.cols(); ++j) {
            const double target = i == j ? 1.0 : 0.0;
            const double difference = gram(i, j) - target;
            error += difference * difference;
        }
    }
    require(std::sqrt(error) < 1e-5, "Q is not orthogonal");
    const auto wide = make_matrix(5, 9);
    const auto wide_qr = lora_svd::modified_gram_schmidt_qr(wide);
    const auto reconstructed = lora_svd::gemm(wide_qr.q, wide_qr.r, lora_svd::GemmBackend::Scalar);
    double reconstruction_error = 0.0;
    for (std::size_t i = 0; i < wide.rows(); ++i) {
        for (std::size_t j = 0; j < wide.cols(); ++j) {
            const double difference = reconstructed(i, j) - wide(i, j);
            reconstruction_error += difference * difference;
        }
    }
    require(std::sqrt(reconstruction_error) < 1e-5, "wide QR reconstruction failed");
}

void gemm_scalar_avx2_parity() {
    if (!lora_svd::cpu_supports_avx2_fma()) return;
    const auto a = make_matrix(17, 19);
    const auto b = make_matrix(19, 13);
    const auto scalar = lora_svd::gemm(a, b, lora_svd::GemmBackend::Scalar);
    const auto avx = lora_svd::gemm(a, b, lora_svd::GemmBackend::AVX2);
    for (std::size_t i = 0; i < scalar.rows(); ++i) {
        for (std::size_t j = 0; j < scalar.cols(); ++j) require_near(avx(i, j), scalar(i, j), 1e-10, "AVX2 GEMM mismatch");
    }
    const auto wide_a = make_matrix(9, 70);
    const auto wide_b = make_matrix(70, 11);
    const auto wide_scalar = lora_svd::gemm(wide_a, wide_b, lora_svd::GemmBackend::Scalar);
    const auto wide_avx = lora_svd::gemm(wide_a, wide_b, lora_svd::GemmBackend::AVX2);
    for (std::size_t i = 0; i < wide_scalar.rows(); ++i) {
        for (std::size_t j = 0; j < wide_scalar.cols(); ++j) require_near(wide_avx(i, j), wide_scalar(i, j), 1e-10, "blocked AVX2 GEMM mismatch");
    }
    const auto scalar_t = lora_svd::gemm_transpose_a(a, a, lora_svd::GemmBackend::Scalar);
    const auto avx_t = lora_svd::gemm_transpose_a(a, a, lora_svd::GemmBackend::AVX2);
    for (std::size_t i = 0; i < scalar_t.rows(); ++i) {
        for (std::size_t j = 0; j < scalar_t.cols(); ++j) require_near(avx_t(i, j), scalar_t(i, j), 1e-10, "AVX2 transpose GEMM mismatch");
    }
}

std::vector<lora_svd::LayerSpectrum> allocator_layers() {
    return {
        {"attention", 128, 128, {30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13}},
        {"mlp", 256, 128, {20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5}},
        {"router", 64, 64, {14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3}},
        {"expert", 512, 128, {18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3}}
    };
}

double error_for(const lora_svd::LayerSpectrum& layer, std::size_t rank) {
    double value = 0.0;
    for (std::size_t i = std::min(rank, layer.singular_values.size()); i < layer.singular_values.size(); ++i) {
        value += layer.singular_values[i] * layer.singular_values[i];
    }
    return value;
}

void allocator_dp_optimality() {
    const auto layers = allocator_layers();
    const std::size_t budget = 8 * (128 + 128) + 8 * (256 + 128) + 16 * (64 + 64) + 8 * (512 + 128);
    const auto optimal = lora_svd::optimize_rank_allocation(layers, budget);
    const auto baselines = lora_svd::compare_rank_allocators(layers, budget);
    require(optimal.total_parameters <= budget, "DP exceeded budget");
    require(optimal.total_error <= baselines.uniform.total_error + 1e-12, "DP worse than uniform");
    require(optimal.total_error <= baselines.greedy.total_error + 1e-12, "DP worse than greedy");
    double brute_force_best = 1e300;
    for (std::size_t a = 0; a < lora_svd::kRankChoiceCount; ++a) {
        for (std::size_t b = 0; b < lora_svd::kRankChoiceCount; ++b) {
            for (std::size_t c = 0; c < lora_svd::kRankChoiceCount; ++c) {
                for (std::size_t d = 0; d < lora_svd::kRankChoiceCount; ++d) {
                    const std::size_t ranks[] = {lora_svd::kRankChoices[a], lora_svd::kRankChoices[b], lora_svd::kRankChoices[c], lora_svd::kRankChoices[d]};
                    std::size_t cost = 0;
                    double error = 0.0;
                    for (std::size_t i = 0; i < layers.size(); ++i) {
                        cost += ranks[i] * (layers[i].rows + layers[i].cols);
                        error += error_for(layers[i], ranks[i]);
                    }
                    if (cost <= budget && error < brute_force_best) brute_force_best = error;
                }
            }
        }
    }
    require_near(optimal.total_error, brute_force_best, 1e-10, "DP is not exact");
}

void edge_zero_budget() {
    const auto layers = allocator_layers();
    const auto result = lora_svd::optimize_rank_allocation(layers, 0);
    require(result.total_parameters == 0, "zero budget allocated parameters");
    require(std::all_of(result.ranks.begin(), result.ranks.end(), [](std::size_t rank) { return rank == 0; }), "zero budget rank mismatch");
}

void edge_zero_delta() {
    const std::vector<lora_svd::LayerSpectrum> layers = {{"zero", 32, 32, {0, 0, 0, 0}}};
    const auto result = lora_svd::optimize_rank_allocation(layers, 32 * 64);
    require(result.total_error == 0.0, "zero matrix has nonzero error");
    require(result.ranks[0] == 0, "zero matrix should retain rank zero");
}

void rank_deficient() {
    lora_svd::Matrix matrix(12, 9, 0.0);
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        for (std::size_t j = 0; j < matrix.cols(); ++j) matrix(i, j) = (i + 1.0) * (j + 1.0);
    }
    lora_svd::RandomizedSVDOptions options;
    options.rank = 4;
    options.oversample = 4;
    options.power_iterations = 2;
    const auto result = lora_svd::randomized_svd(matrix, options);
    require(result.singular_values[0] > 1.0, "rank deficient leading singular value missing");
    for (std::size_t i = 1; i < result.singular_values.size(); ++i) require(result.singular_values[i] < 1e-5, "rank deficient tail is too large");
}

void allocation_reports() {
    const auto layers = allocator_layers();
    const auto result = lora_svd::optimize_rank_allocation(layers, 100000);
    const auto baselines = lora_svd::compare_rank_allocators(layers, 100000);
    const auto json = lora_svd::allocation_report_json(layers, result, &baselines);
    const auto csv = lora_svd::allocation_report_csv(layers, result);
    require(json.find("\"layers\"") != std::string::npos && json.find("\"baselines\"") != std::string::npos, "JSON report missing sections");
    require(csv.find("layer,rows,cols,rank,parameters,reconstruction_error") == 0, "CSV header missing");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "expected one test name\n";
        return 2;
    }
    try {
        const std::string name = argv[1];
        if (name == "singular_value_recovery") singular_value_recovery();
        else if (name == "qr_orthogonality") qr_orthogonality();
        else if (name == "gemm_scalar_avx2_parity") gemm_scalar_avx2_parity();
        else if (name == "allocator_dp_optimality") allocator_dp_optimality();
        else if (name == "edge_zero_budget") edge_zero_budget();
        else if (name == "edge_zero_delta") edge_zero_delta();
        else if (name == "rank_deficient") rank_deficient();
        else if (name == "allocation_reports") allocation_reports();
        else throw std::runtime_error("unknown test name");
        std::cout << name << " PASS\n";
    } catch (const std::exception& error) {
        std::cerr << argv[1] << " FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
