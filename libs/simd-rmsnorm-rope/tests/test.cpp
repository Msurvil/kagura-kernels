// SPDX-License-Identifier: MIT
#include "simd_rmsnorm_rope.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace simd_rmsnorm_rope;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(expr) CHECK((expr) == Status::Ok)
#define INVALID(expr) CHECK((expr) == Status::InvalidArgument)

constexpr auto inf = std::numeric_limits<float>::infinity();

template<Element T>
constexpr const char* type_name() {
    if constexpr (std::same_as<T, float>) return "fp32";
    if constexpr (std::same_as<T, fp16>) return "fp16";
    return "bf16";
}

template<Element T>
double number(T value) { return static_cast<float>(value); }

template<Element T>
T random_value() {
    static std::uint32_t state = 12345;
    state = state * 1664525u + 1013904223u;
    return T(static_cast<float>(state >> 8) / 4194304.0f - 2.0f);
}

template<Element T>
std::vector<T> random_vector(std::size_t size) {
    std::vector<T> values(size);
    std::generate(values.begin(), values.end(), random_value<T>);
    return values;
}

template<Element T>
struct Errors {
    double max_abs = 0;
    double max_rel = 0;

    void compare(T actual, T expected) {
        const double ref = number(expected);
        const double diff = std::abs(number(actual) - ref);
        const double rel = diff / std::max(1e-3, std::abs(ref));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, rel);
        constexpr double tolerance = std::same_as<T, float> ? 5e-6 :
                                     std::same_as<T, fp16> ? 1.1e-3 : 8.1e-3;
        if (!(diff <= 4e-6 + tolerance * std::abs(ref))) {
            std::fprintf(stderr, "%s actual=%.9g expected=%.9g abs=%.9g rel=%.9g\n",
                         type_name<T>(), number(actual), ref, diff, rel);
            std::exit(1);
        }
    }

    void report(const char* reference) const {
        std::printf("%s vs %s max_abs=%.6g max_rel=%.6g (denominator floor 1e-3)\n",
                    type_name<T>(), reference, max_abs, max_rel);
    }
};

void formats() {
    CHECK(fp16(1.0f).bits == 0x3c00);
    CHECK(fp16(-0.0f).bits == 0x8000);
    CHECK(fp16(65504.0f).bits == 0x7bff);
    CHECK(fp16(65520.0f).bits == 0x7c00);
    CHECK(fp16(0x1p-24f).bits == 1);
    CHECK(fp16(0x1p-25f).bits == 0);
    CHECK(fp16(0x1.8p-24f).bits == 2);
    CHECK(fp16(1.0f + 0x1p-11f).bits == 0x3c00);
    CHECK(fp16(1.0f + 3 * 0x1p-11f).bits == 0x3c02);
    CHECK(bf16(1.0f + 0x1p-8f).bits == 0x3f80);
    CHECK(bf16(1.0f + 3 * 0x1p-8f).bits == 0x3f82);
    CHECK(bf16(-inf).bits == 0xff80);
    const auto nan = std::bit_cast<float>(0x7f800001u);
    CHECK(std::isnan(number(bf16(nan))));
    CHECK(std::isnan(number(fp16(nan))));
    for (unsigned i = 0; i < 65536; ++i) {
        fp16 half;
        bf16 brain;
        half.bits = brain.bits = static_cast<std::uint16_t>(i);
        const float h = static_cast<float>(half);
        const float b = static_cast<float>(brain);
        if (std::isnan(h)) CHECK(fp16(h).bits == (i | 0x200u));
        else CHECK(fp16(h).bits == i);
        if (!std::isnan(b)) CHECK(bf16(b).bits == i);
        CHECK(std::bit_cast<std::uint32_t>(b) == (i << 16));
    }
}

struct Tables {
    static constexpr std::size_t rows = 19;
    std::size_t dim;
    std::vector<float> c, s;

    Tables(std::size_t d, RopeConfig config) : dim(d), c(rows * (d / 2)), s(c.size()) {
        OK(rope_precompute_tables(c.data(), s.data(), rows, dim, config));
    }

    RopeTables view() const { return {c.data(), s.data(), rows, dim}; }
};

void tables() {
    constexpr std::size_t pairs = 64;
    for (auto scaling : {Scaling::Standard, Scaling::NTK, Scaling::YaRN}) {
        const Tables table(128, {scaling, 10000, 8, 4096, 32, 1, 1.25f});
        const double magnitude = scaling == Scaling::YaRN ? 1.25 : 1.0;
        for (std::size_t i = 0; i < pairs; ++i) {
            const double index = static_cast<double>(i);
            const double base = scaling == Scaling::NTK ? 10000 * std::pow(8.0, 128.0 / 126) : 10000;
            double freq = std::pow(base, -index / 64);
            if (scaling == Scaling::YaRN) {
                // The fast and slow correction indices are 20.944... and 45.026...
                const double blend = std::clamp((index - 20) / 26, 0.0, 1.0);
                freq = std::lerp(freq, freq / 8, blend);
            }
            for (std::size_t p = 0; p < Tables::rows; ++p) {
                const auto pos = p * pairs + i;
                const double angle = static_cast<double>(p) * freq;
                CHECK(std::abs(table.c[pos] - magnitude * std::cos(angle)) < 8e-8);
                CHECK(std::abs(table.s[pos] - magnitude * std::sin(angle)) < 8e-8);
            }
        }
    }
    const Tables ntk(2, {Scaling::NTK, 5000, 4});
    CHECK(std::abs(ntk.s[8] - std::sin(8.0)) < 5e-8);
    const Tables normal(34, {Scaling::Standard, 12345});
    const Tables identity(34, {Scaling::YaRN, 12345, 1, 8192, 12, 2});
    CHECK(normal.c == identity.c && normal.s == identity.s);
}

template<Element T>
void backend_api() {
    const auto backend = best_backend<T>();
    std::printf("%s backend %s\n", type_name<T>(), backend == Backend::AVX2 ? "AVX2" : "Scalar");
    std::array<T, 8> data{};
    T weight[8]{};
    const auto result = rmsnorm(data.data(), weight, data.data(), 1, 8, 1e-6f, Backend::AVX2);
    CHECK(result == (backend == Backend::AVX2 ? Status::Ok : Status::UnsupportedBackend));
    CHECK(rmsnorm(data.data(), weight, data.data(), 1, 8, 1e-6f, static_cast<Backend>(42)) ==
          Status::UnsupportedBackend);
}

void api() {
    backend_api<float>();
    backend_api<fp16>();
    backend_api<bf16>();
    float x[]{1, 2, 3, 4}, weight[]{1, 1}, y[]{9, 9, 9, 9};
    float c[2]{}, s[2]{};
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    INVALID(rope_precompute_tables(c, s, 2, 3));
    INVALID(rope_precompute_tables(c, c, 2, 2));
    INVALID(rope_precompute_tables(c, s, huge, 4));
    INVALID(rope_precompute_tables(c, s, 2, 2, {Scaling::Standard, 1}));
    INVALID(rope_precompute_tables(c, s, 2, 2, {Scaling::NTK, 10000, 0}));
    INVALID(rope_precompute_tables(c, s, 2, 2, {Scaling::YaRN, 10000, 4, 128, 2, 3}));
    INVALID(rope_precompute_tables(c, s, 2, 2, {Scaling::YaRN, 10000, 4, 0}));
    INVALID(rope_precompute_tables(c, s, 2, 2, {Scaling::YaRN, 10000, 4, 128, 4, 1, inf}));
    OK(rope_precompute_tables(c, s, 2, 2));
    const RopeTables table{c, s, 2, 2};
    constexpr Shape shape{2, 1, 2};
    std::int32_t pos[]{1, -1};
    constexpr auto layout = Layout::NeoX;
    INVALID(rope_apply(x, y, shape, pos, table, layout));
    pos[1] = 2;
    INVALID(rmsnorm_rope_fused(x, weight, y, shape, pos, table, layout));
    pos[1] = 0;
    INVALID(rope_apply(x, y, shape, pos, {c, s, 2, 4}, layout));
    INVALID(rope_apply(x, y, shape, pos, {c, s, 2, 1}, layout));
    INVALID(rope_apply(x, y, shape, nullptr, table, layout));
    INVALID(rope_apply(x, y, {huge, 2, 2}, pos, table, layout));
    INVALID(rope_apply(x, y, shape, pos, table, static_cast<Layout>(42)));
    INVALID(rmsnorm_rope_fused<float>(x, nullptr, y, shape, pos, table, layout));
    INVALID(rmsnorm<float>(nullptr, weight, y, 2, 2));
    INVALID(rmsnorm(x, weight, y, huge, 2));
    INVALID(rmsnorm(x, weight, y, 1, 0));
    INVALID(rmsnorm(x, weight, y, 2, 2, 0));
    INVALID(rmsnorm(x, weight, y, 2, 2, inf));
    INVALID(rmsnorm_residual(x, y, weight, y, 2, 2));
    INVALID(rmsnorm_residual(x, x, weight, y, 2, 2));
    for (float value : y) CHECK(value == 9);
    OK(rope_apply(x, y, shape, nullptr, {}, layout));
    CHECK(std::equal(std::begin(x), std::end(x), std::begin(y)));
    OK(rmsnorm_rope_fused(x, weight, y, shape, nullptr, {}, layout));
    OK(rmsnorm(x, weight, x, 2, 2));
    CHECK(std::equal(std::begin(x), std::end(x), std::begin(y)));
}

template<Element T>
double reference_scale(const T* x, std::size_t n, float eps) {
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += number(x[i]) * number(x[i]);
    return 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
}

template<Element T>
void test_norm() {
    Errors<T> differential, oracle;
    constexpr auto scalar = Backend::Scalar;
    const auto fast = best_backend<T>();
    constexpr float eps = 1e-6f;
    constexpr std::size_t rows = 3;
    for (std::size_t n : {1u, 7u, 19u, 64u, 128u, 256u, 2048u, 4096u, 5120u}) {
        const auto count = rows * n;
        const auto input = random_vector<T>(count + 1);
        const auto* x = input.data() + 1; // unaligned
        const auto w = random_vector<T>(n);
        const auto res = random_vector<T>(count);
        for (bool residual : {false, true}) {
            auto r1 = res, r2 = res;
            std::vector<T> a(count), b(x, x + count), staged(x, x + count);
            if (residual) {
                OK(rmsnorm_residual(x, r1.data(), w.data(), a.data(), rows, n, eps, scalar));
                OK(rmsnorm_residual(b.data(), r2.data(), w.data(), b.data(), rows, n, eps, fast));
                for (std::size_t i = 0; i < count; ++i) {
                    staged[i] = T(static_cast<float>(x[i]) + static_cast<float>(res[i]));
                    CHECK(number(r1[i]) == number(staged[i]));
                    CHECK(number(r2[i]) == number(staged[i]));
                }
                std::vector<T> separate(count);
                OK(rmsnorm(staged.data(), w.data(), separate.data(), rows, n, eps));
                for (std::size_t i = 0; i < count; ++i) CHECK(number(separate[i]) == number(b[i]));
            } else {
                OK(rmsnorm(x, w.data(), a.data(), rows, n, eps, scalar));
                OK(rmsnorm(b.data(), w.data(), b.data(), rows, n, eps, fast));
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const auto scale = reference_scale(staged.data() + r * n, n, eps);
                for (std::size_t k = 0; k < n; ++k) {
                    const auto j = r * n + k;
                    const auto ref = T(static_cast<float>(number(staged[j]) * scale * number(w[k])));
                    differential.compare(b[j], a[j]);
                    oracle.compare(a[j], ref);
                    oracle.compare(b[j], ref);
                }
            }
        }
    }
    for (auto backend : {scalar, fast}) {
        std::array<T, 67> x{}, y{}, w{}, r{};
        w.fill(T(1.0f));
        for (float fill : {0.0f, 1e-7f, 1e-18f}) {
            x.fill(T(fill));
            constexpr float tiny = 1e-30f;
            OK(rmsnorm(x.data(), w.data(), y.data(), 1, x.size(), tiny, backend));
            const auto expected = T(static_cast<float>(number(x[0]) * reference_scale(x.data(), x.size(), tiny)));
            r.fill(T(-fill));
            for (auto value : y) oracle.compare(value, expected);
            OK(rmsnorm_residual(x.data(), r.data(), w.data(), y.data(), 1, x.size(), tiny, backend));
            for (auto value : y) CHECK(number(value) == 0);
        }
    }
    differential.report("scalar");
    oracle.report("FP64 reference");
}

template<Element T>
std::vector<T> reference_rotation(const T* x, const T* weight, Shape shape,
                                  const std::int32_t* positions, RopeTables table,
                                  Layout layout, float eps) {
    const auto n = shape.head_dim;
    const auto pairs = table.rotary_dim / 2;
    std::vector<T> result(shape.n_tokens * shape.n_heads * n);
    std::vector<double> values(n);
    for (std::size_t row = 0; row < shape.n_tokens * shape.n_heads; ++row) {
        const auto* src = x + row * n;
        const auto inv = weight ? reference_scale(src, n, eps) : 1.0;
        for (std::size_t j = 0; j < n; ++j)
            values[j] = number(src[j]) * inv * (weight ? number(weight[j]) : 1.0);
        const auto pos = static_cast<std::size_t>(positions[row / shape.n_heads]);
        for (std::size_t j = 0; j < pairs; ++j) {
            const auto a = layout == Layout::GPTJ ? 2 * j : j;
            const auto b = layout == Layout::GPTJ ? a + 1 : j + pairs;
            const double real = values[a], imag = values[b];
            const auto c = table.cos[pos * pairs + j], s = table.sin[pos * pairs + j];
            values[a] = real * c - imag * s;
            values[b] = imag * c + real * s;
        }
        for (std::size_t j = 0; j < n; ++j)
            result[row * n + j] = T(static_cast<float>(values[j]));
    }
    return result;
}

template<Element T>
void short_heads(Errors<T>& oracle) {
    // Sweep all pair counts across SIMD boundaries, including heads shorter
    // than a vector. Exact-size input allocations expose overreads to ASan.
    const std::int32_t positions[]{11};
    for (std::size_t n = 2; n <= 40; ++n) {
        auto x = random_vector<T>(n);
        auto w = random_vector<T>(n);
        const Shape shape{1, 1, n};
        for (std::size_t dim = 2; dim <= n; dim += 2) {
            const Tables table(dim, {});
            for (auto layout : {Layout::GPTJ, Layout::NeoX}) {
                const auto ref = reference_rotation(x.data(), w.data(), shape, positions,
                                                    table.view(), layout, 1e-6f);
                for (auto backend : {Backend::Scalar, Backend::Auto}) {
                    std::vector<T> y(n, T(inf));
                    OK(rmsnorm_rope_fused(x.data(), w.data(), y.data(), shape, positions,
                                          table.view(), layout, 1e-6f, backend));
                    for (std::size_t i = 0; i < n; ++i) oracle.compare(y[i], ref[i]);
                }
            }
        }
    }
}

template<Element T>
void test_rotation(bool fused) {
    Errors<T> differential, oracle;
    const std::int32_t positions[]{18, 0, 5, 1, 18};
    constexpr float eps = 1e-6f;
    const auto fast = best_backend<T>();
    for (std::size_t n : {2u, 17u, 35u, 64u, 128u, 256u, 319u}) {
        const Shape shape{std::size(positions), 3, n};
        const auto count = shape.n_tokens * shape.n_heads * n;
        const auto input = random_vector<T>(count + 1);
        const auto* x = input.data() + 1;
        const auto w = random_vector<T>(n);
        for (const auto dim : {n / 2 * 2, n / 4 * 2, (n > 6 ? n / 2 * 2 - 6 : 2)}) {
            if (dim == 0) continue;
            for (auto scaling : {Scaling::Standard, Scaling::NTK, Scaling::YaRN}) {
                const Tables table(dim, {scaling, 5000, 4, 2048, 16, 2, 1.15f});
                for (auto layout : {Layout::GPTJ, Layout::NeoX}) {
                    const auto ref = reference_rotation(x, fused ? w.data() : nullptr, shape,
                                                        positions, table.view(), layout, eps);
                    auto run = [&](const T* src, T* dst, Backend backend) {
                        if (fused) {
                            OK(rmsnorm_rope_fused(src, w.data(), dst, shape, positions,
                                                  table.view(), layout, eps, backend));
                        } else {
                            OK(rope_apply(src, dst, shape, positions, table.view(), layout, backend));
                        }
                    };
                    std::vector<T> a(count), b(count), in_place(x, x + count);
                    run(x, a.data(), Backend::Scalar);
                    run(x, b.data(), fast);
                    run(in_place.data(), in_place.data(), Backend::Auto);
                    for (std::size_t j = 0; j < count; ++j) {
                        differential.compare(b[j], a[j]);
                        oracle.compare(a[j], ref[j]);
                        oracle.compare(b[j], ref[j]);
                        CHECK(number(in_place[j]) == number(b[j]));
                        if (!fused && j % n >= dim) CHECK(number(b[j]) == number(x[j]));
                    }
                    if constexpr (std::same_as<T, float>) {
                        if (fused) {
                            std::vector<T> separate(count);
                            OK(rmsnorm(x, w.data(), separate.data(), count / n, n, eps));
                            OK(rope_apply(separate.data(), separate.data(), shape, positions,
                                          table.view(), layout));
                            for (std::size_t j = 0; j < count; ++j)
                                differential.compare(b[j], separate[j]);
                        }
                    }
                }
            }
        }
    }
    if (fused) {
        short_heads(oracle);
        const Tables table(64, {Scaling::YaRN, 10000, 8});
        const auto w = random_vector<T>(64);
        for (auto backend : {Backend::Scalar, fast}) {
            std::array<T, 64> x{};
            OK(rmsnorm_rope_fused(x.data(), w.data(), x.data(), {1, 1, 64}, positions,
                                  table.view(), Layout::NeoX, 1e-30f, backend));
            for (auto value : x) CHECK(number(value) == 0);
        }
    }
    differential.report("scalar");
    oracle.report("FP64 reference");
}

template<Element T>
void run_tensor_tests(std::string_view name) {
    if (name == "rmsnorm") test_norm<T>();
    else test_rotation<T>(name == "fusion");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    if (name == "formats") formats();
    else if (name == "tables") tables();
    else if (name == "api") api();
    else if (name == "rmsnorm" || name == "rope" || name == "fusion") {
        run_tensor_tests<float>(name);
        run_tensor_tests<fp16>(name);
        run_tensor_tests<bf16>(name);
    } else return 2;
}
