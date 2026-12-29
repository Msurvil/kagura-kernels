#include "simd_act.hpp"

#include <algorithm>
#include <iterator>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <string_view>
#include <vector>

namespace {
using namespace simd_act;
using Limits = std::numeric_limits<float>;
constexpr Backend backends[]{Backend::Scalar, Backend::AVX2};
enum class Function { Silu, Erf, Tanh, Quick, Relu2 };

template<class T>
struct Case {
    Function id;
    const char* name;
    void (*unary)(const T*, T*, std::size_t, Backend);
    void (*in_place)(T*, std::size_t, Backend);
    void (*split)(const T*, const T*, T*, std::size_t, Backend);
    void (*pairs)(const T*, T*, std::size_t, Backend);
};

template<class T>
constexpr Case<T> cases[]{
    {Function::Silu, "silu", silu, silu, swiglu, swiglu_interleaved},
    {Function::Erf, "gelu_erf", gelu_erf, gelu_erf, geglu_erf, geglu_erf_interleaved},
    {Function::Tanh, "gelu_tanh", gelu_tanh, gelu_tanh, geglu_tanh, geglu_tanh_interleaved},
    {Function::Quick, "quick_gelu", quick_gelu, quick_gelu, nullptr, nullptr},
    {Function::Relu2, "relu_squared", relu_squared, relu_squared, nullptr, nullptr}
};

[[noreturn]] void fail(const char* what, double x, double actual, double expected) {
    std::fprintf(stderr, "%s x=%.12g got=%.12g expected=%.12g\n", what, x, actual, expected);
    std::exit(1);
}

void require(bool condition, const char* what) {
    if (!condition) fail(what, 0, 0, 1);
}

double reference(Function id, double x) {
    if (std::isnan(x)) return x;
    if (id == Function::Relu2) return x <= 0 ? 0.0 : x * x;
    if (std::isinf(x)) return x < 0 ? -0.0 : x;
    if (id == Function::Erf) {
        const double z = x / std::numbers::sqrt2;
        // Avoid cancellation in the left tail of each CDF.
        return x * 0.5 * (z < -1 ? std::erfc(-z) : 1 + std::erf(z));
    }
    if (id == Function::Tanh) {
        const double z = std::sqrt(2 / std::numbers::pi) * (x + 0.044715 * x * x * x);
        if (z >= -1) return x * 0.5 * (1 + std::tanh(z));
        const double e = std::exp(2 * z);
        return x * e / (1 + e);
    }
    const double z = id == Function::Silu ? x : 1.702 * x;
    return z < -700 ? -0.0 : x / (1 + std::exp(-z));
}

std::uint32_t distance(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b) || std::signbit(a) != std::signbit(b) ||
        std::isinf(a) != std::isinf(b)) return UINT32_MAX;
    const auto u = std::bit_cast<std::uint32_t>(a);
    const auto v = std::bit_cast<std::uint32_t>(b);
    return std::max(u, v) - std::min(u, v);
}

struct Errors {
    double absolute{}, relative{};
    std::uint32_t ulps{};
    void observe(const char* label, float x, float actual, double ref, std::uint32_t bound) {
        const auto delta = distance(actual, static_cast<float>(ref));
        if (delta > bound) fail(label, x, actual, ref);
        ulps = std::max(ulps, delta);
        if (!std::isfinite(actual)) return;
        const double error = std::abs(actual - ref);
        if (std::abs(x) <= 20) absolute = std::max(absolute, error);
        if (std::abs(ref) >= Limits::min()) relative = std::max(relative, error / std::abs(ref));
    }
    void report(const char* name, Backend b, bool gated) const {
        std::printf("%-6s %-13s %-6s abs %.5e rel %.5e ULP %u\n",
                    b == Backend::Scalar ? "Scalar" : "AVX2", name, gated ? "gated" : "unary",
                    absolute, relative, static_cast<unsigned>(ulps));
        require(relative < 1e-6, "relative error");
        const double max_abs = gated ? 4e-6 : std::string_view(name) == "relu_squared" ? 1.53e-5 : 1e-6;
        require(absolute < max_abs, "absolute error");
    }
};

constexpr float extremes[]{
    -Limits::infinity(), -Limits::max(), -1e6f, -100.f, -0.f, 0.f, 100.f, 1e6f,
    Limits::max(), Limits::infinity(), Limits::quiet_NaN(), -Limits::quiet_NaN(),
    -Limits::min(), Limits::min(), -Limits::denorm_min(), Limits::denorm_min(),
    -3 * Limits::denorm_min(), 3 * Limits::denorm_min()
};

std::uint32_t ulp_bound(Function id, Backend b) {
    if (id == Function::Relu2) return 0;
    if (b == Backend::Scalar) return 1;
    return id == Function::Erf ? 6 : 3;
}

// Optional slow audit. Walk the full bit space in cache-sized chunks,
// including both signs of zero and every NaN payload.
void exhaustive() {
    constexpr std::uint64_t count = 1ull << 32;
    constexpr std::size_t block = 16384;
    std::vector<float> x(block), y(block);
    const auto backend = resolve();
    for (const auto& c : cases<float>) {
        Errors errors;
        for (std::uint64_t offset = 0; offset < count; offset += block) {
            for (std::size_t i = 0; i < block; ++i)
                x[i] = std::bit_cast<float>(static_cast<std::uint32_t>(offset + i));
            c.unary(x.data(), y.data(), block, backend);
            for (std::size_t i = 0; i < block; ++i) {
                const double ref = reference(c.id, x[i]);
                errors.observe(c.name, x[i], y[i], ref, ulp_bound(c.id, backend));
            }
        }
        errors.report(c.name, backend, false);
        std::fflush(stdout);
    }
}

void accuracy() {
    std::vector<float> x;
    // Exactly representable grid, including zero and both endpoints.
    for (int i = -20 * 32768; i <= 20 * 32768; ++i)
        x.push_back(static_cast<float>(i) / 32768);
    for (int i = -120 * 1024; i < -20 * 1024; ++i)
        x.push_back(static_cast<float>(i) / 1024);
    x.insert(x.end(), std::begin(extremes), std::end(extremes));
    // Include tiny magnitudes, neighborhoods of powers of two and large inputs.
    for (std::uint32_t exponent = 0; exponent < 255; ++exponent) {
        for (std::uint32_t j = 0; j < 256; ++j) {
            const auto mantissa = j * 0x7fffffu / 255u;
            const float v = std::bit_cast<float>((exponent << 23) | mantissa);
            x.push_back(v);
            x.push_back(-v);
        }
    }
    std::vector<float> y(x.size()), up(x.size()), gated(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        up[i] = static_cast<float>(static_cast<int>((i * 71) % 511) - 255) / 128;
    std::printf("%zu inputs per operation\n", x.size());
    for (auto backend : backends) {
        if (!available(backend)) continue;
        for (const auto& c : cases<float>) {
            c.unary(x.data(), y.data(), x.size(), backend);
            if (c.split) c.split(x.data(), up.data(), gated.data(), x.size(), backend);
            Errors unary, fused;
            for (std::size_t i = 0; i < x.size(); ++i) {
                const double ref = reference(c.id, x[i]);
                const auto bound = ulp_bound(c.id, backend);
                unary.observe(c.name, x[i], y[i], ref, bound);
                if (c.split) {
                    fused.observe(c.name, x[i], gated[i], ref * up[i], bound + 2);
                    if (distance(gated[i], y[i] * up[i]) != 0)
                        fail("fused rounding", x[i], gated[i], y[i] * up[i]);
                }
            }
            unary.report(c.name, backend, false);
            if (c.split) fused.report(c.name, backend, true);
        }
    }
}

template<class T>
void compare(const T* a, const T* b, std::size_t n, const char* label, std::uint32_t bound = 0) {
    for (std::size_t i = 0; i < n; ++i) {
        const float actual = static_cast<float>(a[i]), expected = static_cast<float>(b[i]);
        if (distance(actual, expected) > bound)
            fail(label, static_cast<double>(i), actual, expected);
    }
}

template<class T>
void layouts() {
    constexpr std::uint32_t parity = std::same_as<T, bf16> ? 65536u : 10u;
    constexpr std::size_t lengths[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 1023};
    for (const auto n : lengths) {
        // Offset the inputs and end them at the allocation boundary.
        std::vector<T> x(n + 1), up(n + 1), pairs(2 * n + 1), ref(n), out(n), check(n);
        T *g = x.data() + 1, *u = up.data() + 1, *p = pairs.data() + 1;
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = p[2 * i] = T(static_cast<float>(static_cast<int>(i * 97 % 401) - 122) / 11);
            u[i] = p[2 * i + 1] = T(static_cast<float>(static_cast<int>(i * 17 % 97) - 30) / 23);
        }
        for (const auto& c : cases<T>) {
            c.unary(g, ref.data(), n, Backend::Scalar);
            for (auto b : {Backend::Auto, Backend::AVX2, Backend::Scalar}) {
                c.unary(g, out.data(), n, b);
                compare(out.data(), ref.data(), n, c.name, parity);
                auto copy = x;
                c.in_place(copy.data() + 1, n, b);
                compare(copy.data() + 1, out.data(), n, "in-place");
                auto padded = x;
                padded.resize(n + 8);
                c.in_place(padded.data() + 1, (n + 7) / 8 * 8, resolve(b));
                compare(padded.data() + 1, out.data(), n, "tail and dispatch");
            }
            if (!c.split) continue;
            c.split(g, u, ref.data(), n, Backend::Scalar);
            for (auto b : {Backend::Auto, Backend::AVX2, Backend::Scalar}) {
                c.split(g, u, out.data(), n, b);
                compare(out.data(), ref.data(), n, c.name, parity);
                c.pairs(p, check.data(), n, b);
                compare(check.data(), out.data(), n, "deinterleave");
                auto ga = x, ua = up, pa = pairs;
                c.split(ga.data() + 1, u, ga.data() + 1, n, b);
                c.split(g, ua.data() + 1, ua.data() + 1, n, b);
                c.pairs(pa.data() + 1, pa.data() + 1, n, b);
                compare(ga.data() + 1, out.data(), n, "gate alias");
                compare(ua.data() + 1, out.data(), n, "up alias");
                compare(pa.data() + 1, out.data(), n, "pairs alias");
            }
        }
    }
}

template<class T>
void special_gates() {
    // Cross all exceptional gate and up values, including zero times infinity.
    constexpr auto n = std::size(extremes) * std::size(extremes);
    std::vector<T> g, up, pairs, out(n), other(n);
    for (auto a : extremes) {
        for (auto b : extremes) {
            g.emplace_back(a);
            up.emplace_back(b);
            pairs.emplace_back(a);
            pairs.emplace_back(b);
        }
    }
    for (auto b : backends) {
        for (const auto& c : cases<T>) {
            if (!c.split) continue;
            c.split(g.data(), up.data(), out.data(), n, b);
            c.pairs(pairs.data(), other.data(), n, b);
            compare(out.data(), other.data(), n, "special pairs");
            for (std::size_t i = 0; i < n; ++i) {
                const float x = static_cast<float>(g[i]);
                const float activated = static_cast<float>(reference(c.id, x));
                const float expected = static_cast<float>(T(activated * static_cast<float>(up[i])));
                const float actual = static_cast<float>(out[i]);
                if (distance(actual, expected) > (std::same_as<T, bf16> ? 65536u : 8u))
                    fail(c.name, x, actual, expected);
            }
        }
    }
}

void bf16_suite() {
    constexpr std::size_t n = 65536;
    std::vector<bf16> x(n), up(n), out(n);
    std::vector<float> xf(n), uf(n), yf(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        x[i] = bf16::from_bits(static_cast<std::uint16_t>(i));
        xf[i] = static_cast<float>(x[i]);
        require(std::bit_cast<std::uint32_t>(xf[i]) == i << 16, "bf16 widening");
        for (auto low : {0u, 0x7fffu, 0x8000u, 0x8001u, 0xffffu}) {
            const auto raw = (i << 16) | low;
            const bool nan = (raw & 0x7fffffffu) > 0x7f800000u;
            const auto expected = nan ? i | 0x40u : i + (low > 0x8000u || (low == 0x8000u && (i & 1)));
            require(bf16(std::bit_cast<float>(raw)).bits == expected, "bf16 round-to-nearest-even");
        }
        up[i] = bf16(static_cast<float>(static_cast<int>(i % 223) - 110) / 64);
        uf[i] = static_cast<float>(up[i]);
    }
    for (auto b : backends) {
        if (!available(b)) continue;
        for (std::size_t k = 0; k < std::size(cases<bf16>); ++k) {
            const auto& c = cases<bf16>[k];
            const auto& f = cases<float>[k];
            for (bool fused : {false, true}) {
                if (fused && !c.split) continue;
                if (fused) {
                    f.split(xf.data(), uf.data(), yf.data(), n, b);
                    c.split(x.data(), up.data(), out.data(), n, b);
                } else {
                    f.unary(xf.data(), yf.data(), n, b);
                    c.unary(x.data(), out.data(), n, b);
                }
                std::uint32_t worst = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const float actual = static_cast<float>(out[i]);
                    const bf16 rounded(yf[i]);
                    if (out[i].bits != rounded.bits && !std::isnan(yf[i]))
                        fail("BF16 narrowing", xf[i], actual, yf[i]);
                    const auto ref = reference(c.id, xf[i]) * (fused ? uf[i] : 1.f);
                    const float expected = static_cast<float>(bf16(static_cast<float>(ref)));
                    const auto error = distance(actual, expected);
                    if (error > 65536u) fail(c.name, xf[i], actual, expected);
                    worst = std::max(worst, error / 65536u);
                }
                std::printf("%s %s %s BF16 ULP %u\n", b == Backend::Scalar ? "Scalar" : "AVX2",
                            c.name, fused ? "gated" : "unary", static_cast<unsigned>(worst));
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view suite = argc == 2 ? argv[1] : "";
    require(available(Backend::Scalar) && available(Backend::Auto), "backend availability");
    require(resolve(Backend::AVX2) == resolve(), "explicit AVX2 or fallback");
    require(resolve() == (available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar), "auto");
    if (suite == "accuracy") accuracy();
    else if (suite == "exhaustive") exhaustive();
    else if (suite == "layouts") {
        layouts<float>();
        layouts<bf16>();
        special_gates<float>();
        special_gates<bf16>();
    } else if (suite == "bf16") bf16_suite();
    else return 2;
}
