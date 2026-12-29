// SPDX-License-Identifier: MIT
#include "sparse/spmv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

std::size_t allocation_count() noexcept;

namespace {

using namespace sparse;
using Floats = std::vector<float>;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

template<class Error = std::invalid_argument, class Fn>
void rejects(Fn fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected an exception");
}

template<class Matrix>
void invalid(std::size_t rows, std::size_t cols, const std::vector<std::size_t>& ptr,
             const std::vector<std::int32_t>& idx, const Floats& val) {
    CHECK(!Matrix::valid_structure(rows, cols, ptr, idx, val));
    rejects([&] { Matrix bad(rows, cols, ptr, idx, val); });
}

template<class Matrix, std::size_t Block>
void structure_tests() {
    const Floats one(Block * Block, 1.0f);
    const Floats two(2 * Block * Block, 1.0f);
    invalid<Matrix>(0, 0, {}, {}, {});
    invalid<Matrix>(Block, Block, {0}, {}, {});
    invalid<Matrix>(Block, Block, {0, 0, 1}, {0}, one);
    invalid<Matrix>(Block, Block, {1, 1}, {0}, one);
    invalid<Matrix>(Block, Block, {0, 0}, {0}, one);
    invalid<Matrix>(Block, Block, {0, 2}, {0}, one);
    invalid<Matrix>(Block * 3, Block, {0, 1, 0, 1}, {0}, one);
    invalid<Matrix>(Block * 2, Block, {0, std::size_t(-1), 1}, {0}, one);
    invalid<Matrix>(Block, Block, {0, 1}, {0}, {});
    invalid<Matrix>(Block, Block, {0, 1}, {0}, two);
    invalid<Matrix>(Block, Block, {0, 1}, {-1}, one);
    invalid<Matrix>(Block, Block, {0, 1}, {1}, one);
    invalid<Matrix>(Block, 0, {0, 1}, {0}, one);
    invalid<Matrix>(Block, 2 * Block, {0, 2}, {1, 0}, two);
    invalid<Matrix>(Block, 2 * Block, {0, 2}, {0, 0}, two);
    invalid<Matrix>(std::size_t(-1), 1, {0}, {}, {});
    invalid<Matrix>(0, std::size_t(-1), {0}, {}, {});
    const Matrix unsorted(Block, 2 * Block, {0, 2}, {1, 0}, two, false);
    CHECK(to_dense(unsorted) == two);
    rejects([&] { Matrix bad(Block, Block, {0, 1}, {-1}, one, false); });
    rejects([&] { Matrix bad(Block, Block, {0, 1}, {1}, one, false); });
}

void validation() {
    structure_tests<Csr, 1>();
    structure_tests<Bsr4x4, 4>();
    invalid<Bsr4x4>(4, 4, {0, 1}, {0}, Floats(15));
    invalid<Bsr4x4>(4, 4, {0, 1}, {0}, Floats(17));
    invalid<Bsr4x4>(5, 4, {0, 0, 1}, {0}, Floats(16, 1));
    invalid<Bsr4x4>(4, 5, {0, 1}, {1}, Floats(16, 1));
    rejects([] { (void)dense_to_csr(3, 2, Floats(5)); });
    rejects([] { (void)dense_to_bsr4x4(1, 1, Floats(2)); });
    rejects<std::length_error>([] { (void)dense_to_csr(std::size_t(-1), 2, {}); });

    const Csr a(1, 2, {0, 1}, {0}, {2});
    const auto b = csr_to_bsr4x4(a);
    const Floats x{1, 2};
    Floats y{5};
    rejects([&] { spmv_csr_f32(a, {}, y); });
    rejects([&] { spmv_bsr4x4_f32(b, x, {}); });
    rejects([&] { spmm_bsr4x4_f32(b, 0, {}, {}); });
    Floats nine(9);
    rejects([&] { spmm_bsr4x4_f32(b, 9, Floats(18), nine); });
    rejects([&] { spmm_bsr4x4_f32(b, 2, Floats(4), y); });
    rejects([&] { spmv_csr_f32(a, x, y, 1, 0, static_cast<Backend>(99)); });
    if (!avx2_available()) {
        rejects<std::runtime_error>([&] { spmv_csr_f32(a, x, y, 1, 0, Backend::AVX2); });
        rejects<std::runtime_error>([&] { spmv_bsr4x4_f32(b, x, y, 1, 0, Backend::AVX2); });
    }
    CHECK(y[0] == 5);
}

void conversion() {
    const Floats dense{
        1, 0, 0, 4, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 2, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 3,
        0, 0, 0, 0, 5, 0};
    const auto csr = dense_to_csr(5, 6, dense);
    const auto bsr = csr_to_bsr4x4(csr);
    CHECK(std::ranges::equal(csr.row_ptr(), std::array{0u, 2u, 2u, 3u, 4u, 5u}));
    CHECK(std::ranges::equal(csr.col_idx(), std::array{0, 3, 1, 5, 4}));
    CHECK(std::ranges::equal(bsr.row_ptr(), std::array{0u, 2u, 3u}));
    CHECK(std::ranges::equal(bsr.col_idx(), std::array{0, 1, 1}));
    CHECK(bsr.values().size() == 48 && bsr.values()[9] == 2 && bsr.values()[29] == 3);
    CHECK(to_dense(csr) == dense);
    CHECK(to_dense(bsr) == dense);
    CHECK(to_dense(dense_to_bsr4x4(5, 6, dense)) == dense);
    const Csr repeated(1, 5, {0, 3}, {4, 0, 4}, {1, 2, 3}, false);
    CHECK(to_dense(repeated) == Floats({2, 0, 0, 0, 4}));
    CHECK(to_dense(csr_to_bsr4x4(repeated)) == to_dense(repeated));
    auto source = csr;
    auto target = std::move(source);
    CHECK(source.rows() == 0 && source.cols() == 0 && source.row_ptr().size() == 1);
    spmv_csr_f32(source, {}, {});
    source = std::move(target);
    CHECK(to_dense(source) == dense && to_dense(target).empty());
    for (std::size_t rows = 0; rows < 12; ++rows) {
        for (std::size_t cols = 0; cols < 12; ++cols) {
            Floats values(rows * cols);
            for (std::size_t i = 1; i < values.size(); i += 3) values[i] = static_cast<float>(i);
            const auto a = dense_to_csr(rows, cols, values);
            CHECK(to_dense(a) == values);
            const auto indirect = csr_to_bsr4x4(a);
            const auto direct = dense_to_bsr4x4(rows, cols, values);
            CHECK(to_dense(indirect) == values);
            CHECK(std::ranges::equal(direct.row_ptr(), indirect.row_ptr()));
            CHECK(std::ranges::equal(direct.col_idx(), indirect.col_idx()));
            CHECK(std::ranges::equal(direct.values(), indirect.values()));
        }
    }
}

bool same_bits(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

// Dyadic inputs stay exactly representable. For general FP32 input, bound
// rounding against an independent double-precision dot using absolute products.
void oracle(const Floats& dense, std::size_t rows, std::size_t cols,
            const Floats& x, const Floats& initial, const Floats& result,
            double alpha, double beta, bool exact) {
    for (std::size_t i = 0; i < result.size(); ++i) {
        double dot = 0, magnitude = 0;
        for (std::size_t j = 0; j < cols; ++j) {
            const double term = static_cast<double>(dense[(i % rows) * cols + j]) * x[(i / rows) * cols + j];
            dot += term;
            magnitude += std::abs(term);
        }
        const double expected = alpha * dot + beta * initial[i];
        if (exact) {
            CHECK(result[i] == expected);
        } else {
            const double scale = std::abs(alpha) * magnitude + std::abs(beta * initial[i]);
            const double bound = (static_cast<double>(cols) / 4 + 12) *
                                 std::numeric_limits<float>::epsilon() * scale;
            CHECK(std::abs(result[i] - expected) <= bound);
        }
    }
}

template<class Run>
void compare(const Floats& dense, std::size_t rows, std::size_t cols,
             const Floats& x, const Floats& initial, float alpha, float beta, bool exact, Run run) {
    Floats scalar = initial;
    run(scalar, Backend::Scalar);
    oracle(dense, rows, cols, x, initial, scalar, alpha, beta, exact);
    for (const auto backend : {Backend::Auto, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) continue;
        Floats output = initial;
        run(output, backend);
        CHECK(std::ranges::equal(scalar, output, same_bits));
    }
}

void scenario(std::size_t rows, std::size_t cols, bool exact) {
    // Include empty and singleton rows, short tails, long rows, and an empty block row.
    const auto value = [exact](std::size_t i) {
        const auto n = static_cast<int>((i * 31 + i * i * 7 + 19) % 23) - 11;
        return static_cast<float>(n == 0 ? -3 : n) / (exact ? 8.0f : 7.3f);
    };
    Floats dense(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (r == 0 || (r >= 12 && r < 16) || (r == 1 && c + 1 != cols)) continue;
            if (r >= 3 && r < 11 && c >= r + 5) continue; // lengths 8..15
            if (r >= 11 && (r * 7 + c * 3) % 5 < 3) continue;
            dense[r * cols + c] = value(r * cols + c);
        }
    }
    if (rows == 1 && cols != 0) dense.back() = -1;
    const auto a = dense_to_csr(rows, cols, dense);
    const auto b = csr_to_bsr4x4(a);
    for (std::size_t m = 1; m <= 8; ++m) {
        Floats x(m * cols), initial(m * rows);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = value(i + 4);
        for (std::size_t i = 0; i < initial.size(); ++i) initial[i] = value(i + 1);
        const float a1 = exact ? -1.5f : -1.23f;
        const float b1 = exact ? 0.25f : 0.37f;
        for (auto [alpha, beta] : {std::pair{1.0f, 0.0f}, {1.0f, 1.0f}, {a1, b1},
                                  {0.0f, -2.0f}, {0.0f, 0.0f}, {-0.5f, 0.0f}}) {
            if (m == 1) {
                compare(dense, rows, cols, x, initial, alpha, beta, exact, [&](Floats& y, Backend mode) {
                    spmv_csr_f32(a, x, y, alpha, beta, mode);
                });
                compare(dense, rows, cols, x, initial, alpha, beta, exact, [&](Floats& y, Backend mode) {
                    spmv_bsr4x4_f32(b, x, y, alpha, beta, mode);
                });
            }
            compare(dense, rows, cols, x, initial, alpha, beta, exact, [&](Floats& y, Backend mode) {
                spmm_bsr4x4_f32(b, m, x, y, alpha, beta, mode);
            });
        }
    }
}

void kernels() {
    for (auto [rows, cols] : {std::pair{0u, 0u}, {0u, 3u}, {5u, 0u}, {1u, 1u}, {3u, 2u},
                              {4u, 4u}, {6u, 7u}, {17u, 17u}, {18u, 26u}, {19u, 35u},
                              {20u, 64u}, {23u, 1031u}}) {
        scenario(rows, cols, true);
        scenario(rows, cols, false);
    }
    const Csr a(1, 1, {0, 1}, {0}, {-2});
    const auto b = csr_to_bsr4x4(a);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto mode : {Backend::Scalar, Backend::Auto}) {
        Floats y{nan};
        spmv_csr_f32(a, Floats{3}, y, 1, 0, mode);
        CHECK(y[0] == -6);
        spmv_csr_f32(a, Floats{nan}, y, 0, 2, mode);
        CHECK(y[0] == -12);
        y = Floats(8, nan);
        spmm_bsr4x4_f32(b, 8, Floats(8, 3), y, 1, 0, mode);
        CHECK(y == Floats(8, -6));
        spmm_bsr4x4_f32(b, 8, Floats(8, nan), y, 0, 2, mode);
        CHECK(y == Floats(8, -12));
    }
}

void allocation() {
    const auto a = dense_to_csr(7, 19, Floats(7 * 19, 1));
    const auto b = csr_to_bsr4x4(a);
    Floats x(19, 1), y(7), xx(8 * 19, 1), yy(8 * 7);
    const auto before = allocation_count();
    for (const auto mode : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        if (mode == Backend::AVX2 && !avx2_available()) continue;
        for (int i = 0; i < 32; ++i) {
            spmv_csr_f32(a, x, y, 1, 0, mode);
            spmv_bsr4x4_f32(b, x, y, 1, 1, mode);
            for (std::size_t m = 1; m <= 8; ++m) {
                spmm_bsr4x4_f32(b, m, std::span(xx).first(m * 19), std::span(yy).first(m * 7), 1, 0, mode);
            }
        }
    }
    CHECK(allocation_count() == before);
    CHECK(y.back() == 38 && yy.back() == 19);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        const std::string_view group(argv[1]);
        if (group == "validation") validation();
        else if (group == "conversion") conversion();
        else if (group == "kernels") kernels();
        else if (group == "allocation") allocation();
        else return 2;
        std::cout << group << " passed (auto = " << (sparse::avx2_available() ? "AVX2/FMA" : "scalar") << ")\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
