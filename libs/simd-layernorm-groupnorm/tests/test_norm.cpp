// SPDX-License-Identifier: MIT
#include <simd_norm/norm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace simd_norm;
using std::size_t;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Failure at line %d: %s\n", __LINE__, #condition); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr std::array<size_t, 6> widths{17, 64, 768, 2048, 4096, 5120};
constexpr std::array backends{Backend::Scalar, Backend::Auto, Backend::AVX2};

template<Element T>
bool available(Backend backend) {
    return backend != Backend::AVX2 || best_backend<T>() == backend;
}

template<Element T>
float as_float(T v) {
    return static_cast<float>(v);
}

template<Element T>
void check_value(T actual, float expected, size_t index) {
    const float value = as_float(actual);
    constexpr float relative = std::same_as<T, float> ? 2e-6f :
                               std::same_as<T, fp16> ? 0.001f : 0.008f;
    const float tol = 1e-6f + relative * std::abs(expected);
    if (!(std::abs(value - expected) <= tol)) {
        std::fprintf(stderr, "Element %zu: got %.9g, expected %.9g (tolerance %.3g)\n",
                     index, value, expected, tol);
        std::exit(EXIT_FAILURE);
    }
}

template<Element T>
std::vector<T> sample(size_t size, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.f, 3.f);
    std::vector<T> data(size);
    for (auto& v : data) v = static_cast<T>(dist(rng));
    return data;
}

// Independent logical (batch, channel, position) indexing and two-pass
// long-double oracle. Only the input and final output use the storage format.
template<Element T>
void check_reference(const T* x, const T* y, size_t n, size_t c, size_t l,
                     size_t groups, Layout layout, bool silu, Options opt) {
    const size_t cg = c / groups;
    const size_t count = cg * l;
    for (size_t batch = 0; batch < n; ++batch) {
        for (size_t group = 0; group < groups; ++group) {
            auto index = [&](size_t i) {
                const size_t channel = group * cg + i / l;
                const size_t position = i % l;
                return layout == Layout::NCL ? (batch * c + channel) * l + position
                                             : (batch * l + position) * c + channel;
            };
            long double mean = 0, var = 0;
            for (size_t i = 0; i < count; ++i) mean += as_float(x[index(i)]);
            mean /= static_cast<long double>(count);
            for (size_t i = 0; i < count; ++i) {
                const long double d = as_float(x[index(i)]) - mean;
                var += d * d;
            }
            var /= static_cast<long double>(count);
            const long double denom = std::sqrt(var + opt.eps);
            for (size_t i = 0; i < count; ++i) {
                const size_t channel = group * cg + i / l;
                const size_t k = index(i);
                long double v = denom == 0 ? 0 : (as_float(x[k]) - mean) / denom;
                if (opt.weight) v *= opt.weight[channel];
                if (opt.bias) v += opt.bias[channel];
                if (silu) v /= 1 + std::exp(-v);
                check_value(y[k], as_float(static_cast<T>(static_cast<float>(v))), k);
            }
        }
    }
}

void conversion() {
    static_assert(fp16(1.f).bits == 0x3c00 && bf16(1.f).bits == 0x3f80);
    CHECK(fp16(-0.f).bits == 0x8000 && bf16(-0.f).bits == 0x8000);
    CHECK(fp16(0x1p-25f).bits == 0 && fp16(0x1p-24f).bits == 1);
    CHECK(fp16(1.f + 0x1p-11f).bits == 0x3c00);
    CHECK(fp16(1.f + 3 * 0x1p-11f).bits == 0x3c02);
    CHECK(fp16(65504.f).bits == 0x7bff && fp16(65520.f).bits == 0x7c00);
    CHECK(bf16(1.f + 0x1p-8f).bits == 0x3f80);
    CHECK(bf16(1.f + 3 * 0x1p-8f).bits == 0x3f82);
    for (unsigned bits = 0; bits < 65536; ++bits) {
        fp16 h;
        bf16 b;
        h.bits = b.bits = static_cast<std::uint16_t>(bits);
        const auto h2 = fp16(as_float(h));
        const auto b2 = bf16(as_float(b));
        CHECK(h2.bits == (std::isnan(as_float(h)) ? bits | 0x200u : bits));
        CHECK(b2.bits == (std::isnan(as_float(b)) ? bits | 0x40u : bits));
    }
}

template<Element T>
void dispatch() {
    auto x = sample<T>(17, 17);
    std::vector<T> y(17, static_cast<T>(42.f)), z(17);
    constexpr auto invalid = Status::InvalidArgument;
    CHECK(layernorm<T>(nullptr, y.data(), 1, 17) == invalid);
    CHECK(layernorm<T>(x.data(), nullptr, 1, 17) == invalid);
    CHECK(layernorm(x.data(), y.data(), 0, 17) == invalid);
    CHECK(layernorm(x.data(), y.data(), 1, 0) == invalid);
    CHECK(layernorm(x.data(), y.data(), std::numeric_limits<size_t>::max(), 17) == invalid);
    CHECK(layernorm(x.data(), y.data(), 1, 17, {.eps = -1.f}) == invalid);
    CHECK(layernorm(x.data(), y.data(), 1, 17, {.eps = std::nanf("")}) == invalid);
    CHECK(layernorm(x.data(), y.data(), 1, 17, {.backend = static_cast<Backend>(99)}) == invalid);
    CHECK(residual_add_layernorm<T>(x.data(), nullptr, y.data(), 1, 17) == invalid);
    CHECK(residual_add_layernorm(x.data(), y.data(), y.data(), 1, 17) == invalid);
    CHECK(groupnorm(x.data(), y.data(), 1, 17, 1, 0, Layout::NCL) == invalid);
    CHECK(groupnorm(x.data(), y.data(), 1, 17, 1, 3, Layout::NLC) == invalid);
    CHECK(groupnorm(x.data(), y.data(), 1, 17, 0, 1, Layout::NLC) == invalid);
    CHECK(groupnorm(x.data(), y.data(), 1, 17, 1, 1, static_cast<Layout>(9)) == invalid);
    if (!available<T>(Backend::AVX2)) {
        CHECK(layernorm(x.data(), y.data(), 1, 17, {.backend = Backend::AVX2})
              == Status::UnsupportedBackend);
    }
    for (T v : y) CHECK(as_float(v) == 42.f);
    CHECK(layernorm(x.data(), y.data(), 1, 17) == Status::Ok);
    CHECK(layernorm(x.data(), z.data(), 1, 17, {.backend = best_backend<T>()}) == Status::Ok);
    for (size_t i = 0; i < 17; ++i) CHECK(as_float(y[i]) == as_float(z[i]));
}

template<Element T>
void constants() {
    for (auto backend : backends) {
        if (!available<T>(backend)) continue;
        for (float eps : {0.f, 1e-5f}) {
            const Options opt{.eps = eps, .backend = backend};
            for (size_t width : {1u, 7u, 8u, 9u, 17u, 5120u}) {
                std::vector<T> x(width, static_cast<T>(321.f));
                CHECK(layernorm(x.data(), x.data(), 1, width, opt) == Status::Ok);
                for (T v : x) CHECK(as_float(v) == 0);
            }
            std::vector<T> x(33, static_cast<T>(-7.f));
            CHECK(groupnorm(x.data(), x.data(), 1, 3, 11, 3, Layout::NLC, true, opt)
                  == Status::Ok);
            for (T v : x) CHECK(as_float(v) == 0);
        }
    }
}

void cancellation() {
    std::mt19937 rng(333);
    for (float sigma : {1e-2f, 1.f}) {
        std::normal_distribution<float> noise(0.f, sigma);
        for (size_t d : widths) {
            std::vector<float> x(3 * d), y(x.size());
            for (auto& v : x) v = 1e5f + noise(rng);
            std::vector<float> delta(x.size());
            std::transform(x.begin(), x.end(), delta.begin(), [](float v) { return v - 1e5f; });
            for (auto backend : backends) {
                if (!available<float>(backend)) continue;
                const Options opt{.backend = backend};
                CHECK(layernorm(x.data(), y.data(), 3, d, opt) == Status::Ok);
                check_reference(x.data(), y.data(), 3, d, 1, 1, Layout::NCL, false, opt);
                CHECK(*std::max_element(y.begin(), y.end()) > 0.5f);
                std::vector<float> residual(x.size(), 1e5f);
                CHECK(residual_add_layernorm(delta.data(), residual.data(), y.data(), 3, d, opt)
                      == Status::Ok);
                CHECK(residual == x);
                check_reference(x.data(), y.data(), 3, d, 1, 1, Layout::NCL, false, opt);
                for (auto layout : {Layout::NCL, Layout::NLC}) {
                    CHECK(groupnorm(x.data(), y.data(), 1, 3, d, 3, layout, false, opt)
                          == Status::Ok);
                    check_reference(x.data(), y.data(), 1, 3, d, 3, layout, false, opt);
                }
            }
        }
    }
}

template<Element T, bool Fused>
void rows() {
    constexpr size_t m = 3;
    for (size_t d : widths) {
        const size_t count = m * d;
        const auto x = sample<T>(count + 1, 1);
        const auto initial = sample<T>(count + 1, 2);
        const auto w = sample<float>(d, 3);
        const auto b = sample<float>(d, 4);
        auto expected = initial;
        for (size_t i = 1; i <= count; ++i) {
            expected[i] = static_cast<T>(as_float(x[i]) + as_float(initial[i]));
        }
        for (int mask = 0; mask < 4; ++mask) {
            Options opt{mask & 1 ? w.data() : nullptr, mask & 2 ? b.data() : nullptr};
            std::vector<T> scalar(count + 1);
            for (auto backend : backends) {
                if (!available<T>(backend)) continue;
                opt.backend = backend;
                auto residual = initial;
                auto y = x; // Deliberately offset the buffers and exercise exact in-place I/O.
                T* out = y.data() + 1;
                if constexpr (Fused) {
                    CHECK(residual_add_layernorm(out, residual.data() + 1, out, m, d, opt)
                          == Status::Ok);
                    for (size_t i = 0; i <= count; ++i) {
                        CHECK(as_float(residual[i]) == as_float(expected[i]));
                    }
                    std::vector<T> separate(count);
                    CHECK(layernorm(expected.data() + 1, separate.data(), m, d, opt) == Status::Ok);
                    for (size_t i = 0; i < count; ++i) CHECK(as_float(out[i]) == as_float(separate[i]));
                } else {
                    CHECK(layernorm(out, out, m, d, opt) == Status::Ok);
                }
                CHECK(as_float(y[0]) == as_float(x[0]));
                check_reference((Fused ? expected : x).data() + 1, out, m, d, 1, 1,
                                Layout::NCL, false, opt);
                if (backend == Backend::Scalar) scalar = y;
                else for (size_t i = 1; i <= count; ++i) check_value(y[i], as_float(scalar[i]), i);
            }
        }
    }
}

template<Element T>
void groups() {
    struct Shape { size_t c, l, g; };
    constexpr Shape shapes[]{{15, 13, 3}, {33, 17, 3}, {27, 1, 3}, {1, 7, 1},
                             {7, 19, 7}, {13, 11, 1}, {64, 32, 4}, {45, 3, 5}};
    constexpr size_t n = 2;
    for (const auto [c, l, g] : shapes) {
        const auto x = sample<T>(n * c * l, 101);
        const auto w = sample<float>(c, 102);
        const auto b = sample<float>(c, 103);
        for (auto layout : {Layout::NCL, Layout::NLC}) {
            for (bool silu : {false, true}) {
                for (int mask = 0; mask < 4; ++mask) {
                    std::vector<T> scalar;
                    for (auto backend : backends) {
                        if (!available<T>(backend)) continue;
                        const Options opt{mask & 1 ? w.data() : nullptr, mask & 2 ? b.data() : nullptr,
                                          1e-4f, backend};
                        auto y = x;
                        CHECK(groupnorm(y.data(), y.data(), n, c, l, g, layout, silu, opt)
                              == Status::Ok);
                        check_reference(x.data(), y.data(), n, c, l, g, layout, silu, opt);
                        if (backend == Backend::Scalar) scalar = y;
                        else for (size_t i = 0; i < y.size(); ++i) check_value(y[i], as_float(scalar[i]), i);
                    }
                }
            }
        }
    }
}

void activation_range() {
    std::vector<float> bias{-1e30f, -110.f, -100.f, -90.f, -60.f, 60.f, 100.f, 1e30f};
    for (int i = -1000; i <= 1000; ++i) bias.push_back(static_cast<float>(i) / 50.f);
    std::vector<float> y(bias.size());
    for (auto backend : backends) {
        if (!available<float>(backend)) continue;
        std::fill(y.begin(), y.end(), 0.f);
        CHECK(groupnorm(y.data(), y.data(), 1, y.size(), 1, 1, Layout::NLC, true,
                        {.bias = bias.data(), .backend = backend}) == Status::Ok);
        for (size_t i = 0; i < y.size(); ++i) {
            const double x = bias[i];
            const auto expected = static_cast<float>(x < -110 ? 0 : x / (1 + std::exp(-x)));
            CHECK(std::abs(y[i] - expected) <= 4e-7f * std::abs(expected) + 0x1p-149f);
        }
    }
}

template<Element T>
bool run_suite(std::string_view suite) {
    if (suite == "dispatch") dispatch<T>();
    else if (suite == "stability") constants<T>();
    else if (suite == "parity") rows<T, false>();
    else if (suite == "residual") rows<T, true>();
    else if (suite == "groupnorm") groups<T>();
    else return false;
    return true;
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite(argv[1]);
    if (suite == "conversion") {
        conversion();
    } else {
        if (suite == "stability") cancellation();
        if (suite == "groupnorm") activation_range();
        CHECK(run_suite<float>(suite));
        CHECK(run_suite<simd_norm::fp16>(suite));
        CHECK(run_suite<simd_norm::bf16>(suite));
    }
    std::printf("%s passed (FP32 backend %s)\n", argv[1],
                simd_norm::best_backend<float>() == simd_norm::Backend::AVX2 ? "AVX2" : "Scalar");
}
