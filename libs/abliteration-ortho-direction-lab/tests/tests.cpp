#include "ortho/ortho.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ortho;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::ostringstream message;
        message.precision(17);
        message << "expected " << expected << ", got " << actual << " (tolerance " << tolerance << ')';
        throw std::runtime_error(message.str());
    }
}

template<class F>
void expect_error(F function) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

Matrix make(std::size_t rows, std::size_t cols, std::initializer_list<double> values) {
    Matrix result(rows, cols);
    check(values.size() == result.data().size(), "bad fixture");
    std::copy(values.begin(), values.end(), result.data().begin());
    return result;
}

Matrix random_matrix(std::size_t rows, std::size_t cols, unsigned seed = 87) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> sample(-1, 1);
    Matrix result(rows, cols);
    for (auto& x : result.data()) x = sample(generator);
    return result;
}

Matrix transpose(const Matrix& a) {
    Matrix result(a.cols(), a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) result(j, i) = a(i, j);
    }
    return result;
}

// Independent reference products, with extended accumulation where available.
Matrix multiply(const Matrix& a, const Matrix& b) {
    check(a.cols() == b.rows(), "incompatible reference product");
    Matrix result(a.rows(), b.cols());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < b.cols(); ++j) {
            long double sum = 0;
            for (std::size_t k = 0; k < a.cols(); ++k) {
                sum += static_cast<long double>(a(i, k)) * b(k, j);
            }
            result(i, j) = static_cast<double>(sum);
        }
    }
    return result;
}

Matrix add(Matrix a, const Matrix& b, double scale = 1.0) {
    check(a.rows() == b.rows() && a.cols() == b.cols(), "shape mismatch");
    for (std::size_t i = 0; i < a.data().size(); ++i) a.data()[i] += scale * b.data()[i];
    return a;
}

double energy(const Matrix& a) {
    long double sum = 0;
    for (double x : a.data()) sum += static_cast<long double>(x) * x;
    return static_cast<double>(sum);
}

void close(const Matrix& a, const Matrix& b, double tolerance = 1e-11) {
    near(std::sqrt(energy(add(a, b, -1))), 0, tolerance);
}

void same_bits(const Matrix& a, const Matrix& b) {
    check(a.rows() == b.rows() && a.cols() == b.cols() &&
          std::memcmp(a.data().data(), b.data().data(), a.data().size_bytes()) == 0, "bit mismatch");
}

void mean_screening() {
    const Matrix pos = make(2, 2, {1, 2, 3, 2}), neg = make(3, 2, {0, 2, 0, 2, 0, 2});
    const auto layer = analyze_layer(pos, neg);
    check(layer.mean_diff == std::vector<double>{2, 0} && layer.direction == layer.mean_diff, "mean diff");
    near(layer.mean_cosine, std::sqrt(0.5));
    near(layer.snr, std::sqrt(6.0));
    AnalysisOptions settings;
    settings.max_mean_cosine = 0.7;
    check(!analyze_layer(pos, neg, settings).selected, "cosine screen");
    settings.max_mean_cosine = 0.71;
    settings.min_snr = 2.4;
    check(analyze_layer(pos, neg, settings).selected, "passing layer");
    settings.min_snr = 2.5;
    check(!analyze_layer(pos, neg, settings).selected, "SNR screen");
    const auto fixed = analyze_layer(make(1, 2, {3, 4}), make(1, 2, {-3, -4}));
    near(fixed.mean_cosine, -1);
    check(fixed.selected && std::isinf(fixed.snr), "opposite constants");
    const auto equal = analyze_layer(neg, neg);
    check(!equal.selected && equal.snr == 0, "zero contrast");
    near(analyze_layer(neg, Matrix(2, 2)).mean_cosine, 0);
    near(analyze_layer(Matrix(1, 2), Matrix(1, 2)).mean_cosine, 1);
}

void whitening() {
    AnalysisOptions opts;
    opts.method = Direction::Whitened;
    opts.ridge = 1;
    for (const auto h : {2u, 7u}) {
        Matrix pos(2, h), neg(2, h);
        pos(0, 0) = 3;
        pos(0, 1) = 2;
        pos(1, 0) = 1;
        neg(0, 0) = neg(0, 1) = 1;
        neg(1, 0) = neg(1, 1) = -1;
        if (h > 2) pos(0, 2) = pos(1, 2) = 3;
        // Eigenvalues 4 and 0 along (1,1) and (1,-1).
        const auto layer = analyze_layer(pos, neg, opts);
        near(layer.direction[0], 1.5 / std::sqrt(5.0) + 0.5);
        near(layer.direction[1], 1.5 / std::sqrt(5.0) - 0.5);
        near(layer.mean_diff[0], 2);
        if (h > 2) near(layer.direction[2], 3);
    }
    opts.ridge = 0.25;
    near(analyze_layer(make(1, 1, {2}), Matrix(1, 1), opts).direction[0], 4);

    // Recover the complete whitening transform by varying only the mean shift.
    // Pairs of opposite observations keep the sample mean at zero.
    const auto samples = random_matrix(5, 7);
    Matrix centered(10, 7);
    for (std::size_t i = 0; i < samples.rows(); ++i) {
        for (std::size_t j = 0; j < samples.cols(); ++j) {
            centered(i, j) = samples(i, j);
            centered(i + 5, j) = -samples(i, j);
        }
    }
    Matrix transform(7, 7), identity(7, 7);
    for (std::size_t k = 0; k < 7; ++k) {
        Matrix shifted = centered;
        for (std::size_t i = 0; i < shifted.rows(); ++i) shifted(i, k) += 1;
        const auto layer = analyze_layer(shifted, centered, opts);
        for (std::size_t j = 0; j < 7; ++j) transform(j, k) = layer.direction[j];
        identity(k, k) = 1;
    }
    Matrix covariance = multiply(transpose(centered), centered);
    for (auto& x : covariance.data()) x /= 9;
    covariance = add(covariance, identity, opts.ridge);
    close(multiply(multiply(transform, covariance), transpose(transform)), identity);
}

void pca() {
    AnalysisOptions opts;
    opts.method = Direction::PCA;
    for (const auto h : {2u, 7u}) {
        Matrix pos(2, h), neg(2, h);
        pos(0, 0) = pos(0, 1) = 3;
        pos(1, 0) = 1;
        pos(1, 1) = -1;
        for (std::size_t i = 0; i < pos.data().size(); ++i) neg.data()[i] = -pos.data()[i];
        opts.components = 1;
        const auto one = analyze_layer(pos, neg, opts);
        near(one.direction[0], 3);
        near(one.direction[1], 3);
        opts.components = 2;
        const auto two = analyze_layer(pos, neg, opts);
        near(two.direction[0], 4);
        near(two.direction[1], 2);
    }
    opts.components = 1;
    const auto removed = analyze_layer(make(2, 2, {1, 5, 1, -5}), make(2, 2, {-1, 5, -1, -5}), opts);
    check(!removed.selected, "PCA removed all signal");
}

void gram_schmidt() {
    Matrix candidates = random_matrix(257, 8);
    for (std::size_t i = 0; i < candidates.rows(); ++i) {
        candidates(i, 7) = candidates(i, 0) + 1e-9 * candidates(i, 7);
    }
    const auto u = orthonormalize(candidates);
    check(u.rows() == 257 && u.cols() == 8, "unexpected rank");
    Matrix identity(8, 8);
    for (std::size_t j = 0; j < 8; ++j) identity(j, j) = 1;
    close(multiply(transpose(u), u), identity, 1e-13);
    close(multiply(u, multiply(transpose(u), candidates)), candidates);
}

void degeneracy() {
    auto u = orthonormalize(make(3, 5, {0, 1, -2, 1, 0, 0, 1, -2, 1, 0, 0, 0, 0, 1e-14, 1e-200}));
    check(u.cols() == 2, "dependent or tiny directions");
    near(u(2, 1), 1);
    const auto empty = orthonormalize(Matrix(9, 4));
    check(empty.rows() == 9 && !empty.cols(), "rank zero");
    const auto w = random_matrix(11, 9);
    const auto result = project(w, empty);
    same_bits(result.weights, w);
    near(result.metrics.preserved_energy_ratio, 1);
    near(result.metrics.residual_alignment, 0);
    same_bits(apply_lora(w, export_lora(w, empty)), w);
    near(project(Matrix(11, 9), orthonormalize(random_matrix(9, 3))).metrics.preserved_energy_ratio, 1);
}

void verify_projection(Side side) {
    const Matrix w = random_matrix(29, 67);
    const auto u = orthonormalize(random_matrix(side == Side::Right ? w.cols() : w.rows(), 5, 123));
    const auto p = project(w, u, side);
    const auto projector = multiply(u, transpose(u));
    const auto removed = side == Side::Right ? multiply(w, projector) : multiply(projector, w);
    close(p.weights, add(w, removed, -1));
    const auto residual = side == Side::Right ? multiply(p.weights, u) : multiply(transpose(u), p.weights);
    near(std::sqrt(energy(residual)), 0, 1e-12);
    near(p.metrics.residual_alignment, 0);
    Matrix in_place = w;
    const auto metrics = project_in_place(in_place, u, side);
    same_bits(in_place, p.weights);
    near(metrics.preserved_energy_ratio, p.metrics.preserved_energy_ratio);
}

void right_projection() { verify_projection(Side::Right); }
void left_projection() { verify_projection(Side::Left); }

void idempotence() {
    const auto w = random_matrix(45, 45);
    const auto u = orthonormalize(random_matrix(45, 6, 3));
    for (auto side : {Side::Right, Side::Left}) {
        const auto once = project(w, u, side);
        const auto twice = project(once.weights, u, side);
        close(once.weights, twice.weights);
        near(twice.metrics.preserved_energy_ratio, 1);
    }
}

void energy_test() {
    const auto w = random_matrix(103, 103);
    const auto u = orthonormalize(random_matrix(103, 8, 79));
    for (auto side : {Side::Right, Side::Left}) {
        const auto p = project(w, u, side);
        const auto removed = side == Side::Right ? multiply(w, u) : multiply(transpose(u), w);
        near(energy(w), energy(p.weights) + energy(removed), 1e-10);
        near(p.metrics.preserved_energy_ratio, energy(p.weights) / energy(w), 1e-14);
    }
    for (double scale : {1.0, 1e-200, 1e200}) {
        const auto scaled = make(1, 2, {3 * scale, 4 * scale});
        near(project(scaled, make(2, 1, {1, 0})).metrics.preserved_energy_ratio, 0.64);
    }
    const auto tiny = make(1, 1, {std::numeric_limits<double>::denorm_min()});
    near(project(tiny, make(1, 1, {1})).metrics.preserved_energy_ratio, 0);
}

void lora() {
    const Matrix w = random_matrix(31, 89), snapshot = w;
    for (auto side : {Side::Right, Side::Left}) {
        const auto u = orthonormalize(random_matrix(side == Side::Right ? w.cols() : w.rows(), 7, 23));
        const auto p = project(w, u, side);
        const auto delta = export_lora(w, u, side);
        same_bits(p.adapter.A, delta.A);
        same_bits(p.adapter.B, delta.B);
        if (side == Side::Right) {
            close(delta.A, add(Matrix(w.rows(), u.cols()), multiply(w, u), -1));
            same_bits(delta.B, transpose(u));
        } else {
            close(delta.A, add(Matrix(u.rows(), u.cols()), u, -1));
            close(delta.B, multiply(transpose(u), w));
        }
        close(add(w, multiply(delta.A, delta.B)), p.weights);
        const auto adapted = apply_lora(w, delta);
        same_bits(adapted, p.weights);
        close(apply_lora(adapted, delta, Backend::Auto, -1), w);
        same_bits(w, snapshot);
    }
}

void dispatch() {
    check(resolve_backend(Backend::Scalar) == Backend::Scalar, "forced scalar");
    const auto selected = avx2_available() ? Backend::AVX2 : Backend::Scalar;
    check(resolve_backend() == selected, "auto selection");
    const auto w = random_matrix(27, 33), u = orthonormalize(random_matrix(33, 4));
    same_bits(project(w, u).weights, project(w, u, Side::Right, selected).weights);
    if (!avx2_available()) {
        expect_error([&] { project(w, u, Side::Right, Backend::AVX2); });
    }
}

void parity() {
    for (const std::size_t width : {1, 2, 3, 4, 7, 8, 15, 16, 17, 29, 32, 63, 127, 5120}) {
        const auto w = random_matrix(13, width);
        for (auto side : {Side::Right, Side::Left}) {
            const auto dim = side == Side::Right ? w.cols() : w.rows();
            const auto u = orthonormalize(random_matrix(dim, std::min<std::size_t>(5, dim), 55));
            const auto scalar = project(w, u, side, Backend::Scalar);
            const auto simd = project(w, u, side, Backend::AVX2);
            close(scalar.weights, simd.weights);
            near(scalar.metrics.preserved_energy_ratio, simd.metrics.preserved_energy_ratio);
            near(scalar.metrics.residual_alignment, simd.metrics.residual_alignment);
            const auto delta = export_lora(w, u, side, Backend::AVX2);
            same_bits(apply_lora(w, delta, Backend::AVX2), simd.weights);
        }
    }
}

void invalid_input() {
    const auto w = random_matrix(5, 4);
    expect_error([&] { analyze_layer(w, Matrix(2, 3)); });
    expect_error([&] { analyze_layer(w, Matrix(0, 4)); });
    expect_error([&] { analyze_layer(w, w, {.method = Direction::Whitened, .ridge = 0}); });
    expect_error([&] { analyze_layer(w, w, {.method = Direction::PCA, .components = 0}); });
    expect_error([&] { analyze_layer(w, w, {.max_mean_cosine = 2}); });
    expect_error([&] { orthonormalize(w, -1); });
    expect_error([&] { project(w, Matrix(4, 1)); });
    expect_error([&] { project(w, orthonormalize(w)); });
    expect_error([&] { export_lora(w, Matrix(4, 5)); });
    expect_error([&] { apply_lora(w, {Matrix(5, 1), Matrix(2, 4)}); });
    expect_error([] { Matrix too_large(std::numeric_limits<std::size_t>::max(), 2); });
    auto bad = w;
    bad(1, 2) = std::numeric_limits<double>::quiet_NaN();
    expect_error([&] { analyze_layer(bad, w); });
    expect_error([&] { orthonormalize(bad); });
    expect_error([&] { project(bad, Matrix(4, 0)); });
    expect_error([&] { project(w, bad, Side::Left); });
    expect_error([&] { export_lora(bad, Matrix(4, 0)); });
}

void matrix_io() {
    const Matrix w = random_matrix(8, 13);
    const auto basis = orthonormalize(random_matrix(13, 3));
    const auto adapter = export_lora(w, basis);
    std::stringstream a, b;
    write_matrix(a, adapter.A);
    write_matrix(b, adapter.B);
    const LoRA loaded{read_matrix(a), read_matrix(b)};
    same_bits(adapter.A, loaded.A);
    same_bits(adapter.B, loaded.B);
    same_bits(apply_lora(w, loaded), project(w, basis).weights);
    std::stringstream empty;
    write_matrix(empty, Matrix(10, 0));
    const auto matrix = read_matrix(empty);
    check(matrix.rows() == 10 && !matrix.cols(), "zero-rank matrix format");
    for (const auto* text : {"", "x 0", "-1 1", "1 1", "2 1 1", "1 1 0 0", "1 1 nan", "1 1 1.0x"}) {
        std::istringstream in(text);
        expect_error([&] { read_matrix(in); });
    }
}
} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    const Test tests[] = {
        {"mean_screening", mean_screening}, {"whitening", whitening}, {"pca", pca},
        {"gram_schmidt", gram_schmidt}, {"degeneracy", degeneracy},
        {"right_projection", right_projection}, {"left_projection", left_projection},
        {"idempotence", idempotence}, {"energy", energy_test}, {"lora", lora},
        {"dispatch", dispatch}, {"parity", parity}, {"invalid_input", invalid_input},
        {"matrix_io", matrix_io}
    };
    for (const auto& test : tests) {
        if (argc != 2 || test.name != argv[1]) continue;
        if (test.name == "parity" && !avx2_available()) return 77;
        try {
            test.run();
            return 0;
        } catch (const std::exception& e) {
            std::cerr << test.name << " failed: " << e.what() << '\n';
            return 1;
        }
    }
    std::cerr << "expected one test name\n";
    return 2;
}
