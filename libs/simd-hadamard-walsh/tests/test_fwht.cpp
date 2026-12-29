// SPDX-License-Identifier: MIT
#include "simd_hadamard_walsh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {

using namespace shw;
using Floats = std::vector<float>;
using Mask = std::vector<std::uint8_t>;
constexpr auto ok = Status::Ok;

[[noreturn]] void fail(const char* expression, int line) {
    std::fprintf(stderr, "test_fwht.cpp(%d) failed %s\n", line, expression);
    std::exit(1);
}

#define CHECK(condition) do { if (!(condition)) fail(#condition, __LINE__); } while (false)

std::mt19937 rng(12345);

Floats samples(std::size_t n) {
    Floats data(n);
    for (auto& x : data) x = static_cast<float>(rng() % 100001) / 50000.0f - 1.0f;
    return data;
}

Mask mask(std::size_t n) {
    Mask bits((n + 7) / 8);
    for (auto& b : bits) b = static_cast<std::uint8_t>(rng());
    return bits;
}

double dot(const Floats& x, const Floats& y) {
    double sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i) sum += static_cast<double>(x[i]) * y[i];
    return sum;
}

float max_error(const Floats& x, const Floats& y) {
    CHECK(x.size() == y.size());
    float error = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        CHECK(std::isfinite(x[i] - y[i]));
        error = std::max(error, std::abs(x[i] - y[i]));
    }
    return error;
}

void properties() {
    for (const auto backend : {Backend::Scalar, Backend::Auto}) {
        for (std::size_t n = 1; n <= max_size; n *= 2) {
            const Floats x = samples(n), y = samples(n);
            Floats hx = x, hy(n);
            CHECK(fwht_f32(hx.data(), n, true, backend) == ok);
            CHECK(fwht_f32(y.data(), hy.data(), n, true, backend) == ok);
            CHECK(std::abs(dot(hx, hx) - dot(x, x)) <= 5e-7 * dot(x, x));
            CHECK(std::abs(dot(hx, hy) - dot(x, y)) <= 5e-7 * std::sqrt(dot(x, x) * dot(y, y)));
            CHECK(fwht_f32(hx.data(), n, true, backend) == ok);
            CHECK(max_error(hx, x) < 2e-6f);

            // Integer data and a power-of-two scale have exact binary results.
            // For odd log2(n), check the exact unnormalized identity instead.
            for (auto& v : hx) v = static_cast<float>(rng() % 7) - 3;
            for (auto& v : hy) v = static_cast<float>(rng() % 7) - 3;
            const double original = dot(hx, hy);
            const bool exact_scale = std::countr_zero(n) % 2 == 0;
            CHECK(fwht_f32(hx.data(), n, exact_scale, backend) == ok);
            CHECK(fwht_f32(hy.data(), n, exact_scale, backend) == ok);
            CHECK(dot(hx, hy) == original * (exact_scale ? 1.0 : static_cast<double>(n)));
        }
    }
}

// Independent Sylvester matrix oracle. Check all entries for small vectors
// and selected output rows up to 65536 without building a dense matrix.
void reference() {
    for (std::size_t n = 1; n <= max_size; n *= 2) {
        Floats x(n + 2), out(n + 2, -111);
        for (auto& v : x) v = static_cast<float>(rng() % 101) - 50;
        const Floats saved = x;
        const auto signs = mask(n);
        for (bool rotate : {false, true}) {
            const auto status = rotate
                ? randomized_hadamard_rotate(x.data() + 1, out.data() + 1, signs, n)
                : fwht_f32(x.data() + 1, out.data() + 1, n, false);
            CHECK(status == ok);
            CHECK(x == saved);
            CHECK(out.front() == -111 && out.back() == -111);
            const auto checks = std::min(n, std::size_t{1024});
            for (std::size_t k = 0; k < checks; ++k) {
                const auto i = checks == n ? k : (k == 0 ? n - 1 : (k * 7919) % n);
                double sum = 0;
                for (std::size_t j = 0; j < n; ++j) {
                    const bool neg = rotate && ((signs[j / 8] >> (j % 8)) & 1);
                    const bool flip = (std::popcount(i & j) % 2 != 0) != neg;
                    sum += flip ? -x[j + 1] : x[j + 1];
                }
                const auto scale = rotate ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(n))) : 1.0f;
                CHECK(out[i + 1] == static_cast<float>(sum) * scale);
            }
        }
    }
}

void rotation() {
    for (std::size_t n = 1; n <= max_size; n *= 2) {
        constexpr std::size_t rows = 3;
        const auto signs = mask(n);
        const Floats input = samples(rows * n);
        Floats expected = input, out(rows * n);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t i = 0; i < n; ++i) {
                if ((signs[i / 8] >> (i % 8)) & 1) expected[r * n + i] *= -1;
            }
            CHECK(fwht_f32(expected.data() + r * n, n) == ok);
        }
        CHECK(randomized_hadamard_rotate_rows(input.data(), out.data(), signs, rows, n) == ok);
        CHECK(out == expected);
        out = input;
        CHECK(randomized_hadamard_rotate_rows(out.data(), signs, rows, n) == ok);
        CHECK(out == expected);
        CHECK(std::abs(dot(out, out) - dot(input, input)) <= 5e-7 * dot(input, input));

        Floats spike(n, 0);
        spike[n * 5 / 8] = 1048576.0f;
        CHECK(randomized_hadamard_rotate(spike.data(), signs, n) == ok);
        const auto magnitude = 1048576.0 / std::sqrt(static_cast<double>(n));
        for (float v : spike) CHECK(std::abs(std::abs(v) - magnitude) < 1e-7 * magnitude);
    }
}

int parity() {
    if (!backend_available(Backend::AVX2)) {
        CHECK(native_backend() == Backend::Scalar);
        std::array<float, 16> data{};
        CHECK(fwht_f32(data.data(), data.size(), true, Backend::AVX2) == Status::UnsupportedBackend);
        return 77;
    }
    CHECK(native_backend() == Backend::AVX2);
    float worst = 0;
    for (std::size_t n = 1; n <= max_size; n *= 2) {
        constexpr std::size_t rows = 8;
        const Floats x = samples(rows * n + 2);
        const auto signs = mask(n);
        Floats a = x, b = x;
        for (bool normalize : {false, true}) {
            CHECK(fwht_f32_rows(x.data() + 1, a.data() + 1, rows, n, normalize, Backend::Scalar) == ok);
            CHECK(fwht_f32_rows(x.data() + 1, b.data() + 1, rows, n, normalize, Backend::AVX2) == ok);
            worst = std::max(worst, max_error(a, b));
        }
        CHECK(randomized_hadamard_rotate_rows(a.data() + 1, signs, rows, n, Backend::Scalar) == ok);
        CHECK(randomized_hadamard_rotate_rows(b.data() + 1, signs, rows, n, Backend::AVX2) == ok);
        worst = std::max(worst, max_error(a, b));
        CHECK(a.front() == x.front() && a.back() == x.back());
        CHECK(b.front() == x.front() && b.back() == x.back());
    }
    std::printf("Maximum scalar vs AVX2 error %.9g\n", worst);
    CHECK(worst < 1e-5f);
    return 0;
}

void formats() {
    // A one-element identity exercises every storage bit pattern.
    for (unsigned i = 0; i <= 65535; ++i) {
        auto fp = static_cast<std::uint16_t>(i);
        auto bf = fp;
        CHECK(fwht_fp16(&fp, 1) == ok);
        CHECK(fwht_bf16(&bf, 1) == ok);
        CHECK((i & 0x7fffu) > 0x7c00u ? (fp & 0x7fffu) > 0x7c00u : fp == i);
        CHECK((i & 0x7fffu) > 0x7f80u ? (bf & 0x7fffu) > 0x7f80u : bf == i);
    }
    for (std::size_t n = 4; n <= max_size; n *= 4) {
        const auto exp = static_cast<unsigned>(std::countr_zero(n) / 2);
        std::vector<std::uint16_t> fp(n), bf(n);
        Mask signs((n + 7) / 8, 0);
        signs[0] = 1;
        fp[0] = 0x3c00;
        bf[0] = 0x3f80;
        CHECK(randomized_hadamard_rotate_fp16(fp.data(), signs, n) == ok);
        CHECK(randomized_hadamard_rotate_bf16(bf.data(), signs, n) == ok);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(fp[i] == 0xbc00u - (exp << 10));
            CHECK(bf[i] == 0xbf80u - (exp << 7));
        }
        CHECK(fwht_fp16(fp.data(), n) == ok);
        CHECK(fwht_bf16(bf.data(), n) == ok);
        CHECK(fp[0] == 0xbc00 && bf[0] == 0xbf80);
        for (std::size_t i = 1; i < n; ++i) CHECK(fp[i] == 0 && bf[i] == 0);
    }
    // Halfway cases on either side of an odd mantissa round to even.
    for (std::uint16_t low : {std::uint16_t{0}, std::uint16_t{1}}) {
        std::uint16_t fp[]{static_cast<std::uint16_t>(0x3c00 + low), 0x1000};
        std::uint16_t bf[]{static_cast<std::uint16_t>(0x3f80 + low), 0x3b80};
        CHECK(fwht_fp16(fp, 2, false) == ok);
        CHECK(fwht_bf16(bf, 2, false) == ok);
        CHECK(fp[0] == 0x3c00 + 2 * low && bf[0] == 0x3f80 + 2 * low);
    }
    std::uint16_t subnormal[]{1, 2, 0, 0};
    CHECK(fwht_fp16(subnormal, 4) == ok);
    CHECK(subnormal[0] == 2 && subnormal[1] == 0x8000);
    std::uint16_t overflow[]{0x7bff, 0x7bff};
    CHECK(fwht_fp16(overflow, 2, false) == ok);
    CHECK(overflow[0] == 0x7c00 && overflow[1] == 0);
}

void validation() {
    std::array<float, 32> data{1, 2, 3, 4};
    const auto before = data;
    std::array<std::uint8_t, 1> signs{255};
    for (std::size_t n : {0u, 3u, 12u, 129u, 4095u, 65535u, 131072u}) {
        CHECK(fwht_f32(data.data(), n) == Status::InvalidSize);
        CHECK(randomized_hadamard_rotate(data.data(), signs, n) == Status::InvalidSize);
    }
    CHECK(fwht_f32(nullptr, 16) == Status::NullPointer);
    CHECK(fwht_f32(data.data(), nullptr, 16) == Status::NullPointer);
    CHECK(fwht_f32_rows(nullptr, nullptr, 0, 16) == ok);
    CHECK(fwht_f32_rows(data.data(), std::numeric_limits<std::size_t>::max(), 16) == Status::InvalidSize);
    CHECK(fwht_f32(data.data(), data.data() + 1, 16) == Status::Overlap);
    CHECK(fwht_f32_rows(data.data() + 8, data.data(), 2, 8) == Status::Overlap);
    CHECK(randomized_hadamard_rotate(data.data(), signs, 16) == Status::InsufficientSigns);
    CHECK(randomized_hadamard_rotate(data.data(), {}, 8) == Status::InsufficientSigns);
    const Signs alias{reinterpret_cast<const std::uint8_t*>(data.data()), 2};
    CHECK(randomized_hadamard_rotate(data.data(), alias, 16) == Status::Overlap);
    CHECK(fwht_f32(data.data(), 8, true, static_cast<Backend>(42)) == Status::UnsupportedBackend);
    CHECK(data == before);
    CHECK(fwht_fp16(nullptr, 4) == Status::NullPointer);
    std::uint16_t half = 0x3c00;
    CHECK(randomized_hadamard_rotate_bf16(&half, signs, 16) == Status::InsufficientSigns);
    CHECK(fwht_bf16(&half, 3) == Status::InvalidSize);
    CHECK(half == 0x3c00);
    CHECK(backend_available(Backend::Auto) && backend_available(Backend::Scalar));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view suite = argv[1];
    if (suite == "properties") properties();
    else if (suite == "reference") reference();
    else if (suite == "rotation") rotation();
    else if (suite == "parity") return parity();
    else if (suite == "formats") formats();
    else if (suite == "validation") validation();
    else return 2;
}
