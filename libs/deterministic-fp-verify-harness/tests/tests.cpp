#include "check.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string_view>

namespace test {
namespace {

constexpr auto backends = std::array{Backend::Scalar, Backend::Auto};

void vector_reference() {
    const float p[]{1, -2, 4, 0}, q[]{-1, 3, 0, 2}, zero[4]{};
    for (const auto backend : backends) {
        const auto v = vector_metrics(p, q, backend);
        near(v.cosine, -7 / std::sqrt(21.0 * 14));
        near(v.rmse, 3.5);
        near(v.max_abs, 5);
        near(vector_metrics(p, p, backend).cosine, 1);
        near(vector_metrics(p, zero, backend).cosine, 0);
        near(vector_metrics(zero, zero, backend).cosine, 1);
        near(vector_metrics(zero, zero, backend).rmse, 0);
    }
}

void logit_reference() {
    // Independent reference using explicitly normalized probabilities.
    const float p[]{3, 1, -1, -2, -5, -7, -8, -9, -10};
    const float q[]{3, 1, -1, -2, -9, -11, -17, -4, -10};
    long double sp = 0, sq = 0;
    for (std::size_t i = 0; i < std::size(p); ++i) {
        sp += std::exp(static_cast<long double>(p[i]));
        sq += std::exp(static_cast<long double>(q[i]));
    }
    long double kl = 0, js = 0;
    for (std::size_t i = 0; i < std::size(p); ++i) {
        const auto a = std::exp(static_cast<long double>(p[i])) / sp;
        const auto b = std::exp(static_cast<long double>(q[i])) / sq;
        const auto m = (a + b) * 0.5L;
        kl += a * std::log(a / b);
        js += (a * std::log(a / m) + b * std::log(b / m)) * 0.5L;
    }
    for (const auto backend : backends) {
        const auto l = logit_metrics(p, q, backend);
        near(l.kl, static_cast<double>(kl));
        near(l.js, static_cast<double>(js));
        near(l.js, logit_metrics(q, p, backend).js);
        CHECK(l.top1_match() && l.k == 5 && l.common == 4);
        near(l.top5_overlap(), 0.8);
        near(l.p.margin, 2);
        const float a[]{4}, b[]{-1};
        const auto single = logit_metrics(a, b, backend);
        CHECK(single.k == 1 && single.p.margin == 0 && single.top5_overlap() == 1);
        near(single.kl, 0);
        near(single.js, 0);
    }
}

void full_vocabulary() {
    // The top five values and indices agree. Only the other 131067 logits move.
    std::vector<float> p(131072, -10), q(p.size(), -12);
    std::fill_n(p.begin(), 5, 0.0f);
    std::fill_n(q.begin(), 5, 0.0f);
    const double tail = static_cast<double>(p.size() - 5);
    const double a = 5 / (5 + tail * std::exp(-10.0));
    const double b = 5 / (5 + tail * std::exp(-12.0));
    const double m = (a + b) * 0.5;
    // Uniform within each group, so the two groups give an exact binary reference.
    const auto kl = [](double x, double y) {
        return x * std::log(x / y) + (1 - x) * std::log((1 - x) / (1 - y));
    };
    for (const auto backend : backends) {
        const auto result = logit_metrics(p, q, backend);
        CHECK(result.top1_match() && result.top5_overlap() == 1);
        near(result.kl, kl(a, b), 1e-10);
        near(result.js, (kl(a, m) + kl(b, m)) * 0.5, 1e-10);
    }
}

void compare(Values p, Values q) {
    constexpr auto accelerated = Backend::AVX2;
    const auto v = vector_metrics(p, q, Backend::Scalar), w = vector_metrics(p, q, accelerated);
    near(v.cosine, w.cosine, 1e-5);
    near(v.rmse, w.rmse, 1e-5);
    near(v.max_abs, w.max_abs, 1e-5);
    const auto a = logit_metrics(p, q, Backend::Scalar), b = logit_metrics(p, q, accelerated);
    near(a.kl, b.kl, 1e-5);
    near(a.js, b.js, 1e-5);
    CHECK(a.k == b.k && a.common == b.common);
    CHECK(a.p.indices == b.p.indices && a.q.indices == b.q.indices);
    CHECK(a.p.margin == b.p.margin && a.q.margin == b.q.margin);
    CHECK(a.top1_match() == b.top1_match() && a.top5_overlap() == b.top5_overlap());
}

void parity() {
    std::mt19937 gen(731);
    for (std::size_t n = 1; n <= 137; ++n) {
        std::vector<float> p(n + 1), q(n + 2);
        for (auto& x : p) x = static_cast<float>(gen() % 9);
        for (auto& x : q) x = static_cast<float>(gen() % 7);
        compare(Values(p).subspan(1), Values(q).subspan(2));
    }
    for (auto n : {5120u, 131072u, 131075u}) {
        std::vector<float> p(n), q(n);
        for (auto& x : p) x = static_cast<float>(gen() >> 8) * 0x1p-19f - 16;
        for (auto& x : q) x = static_cast<float>(gen() >> 8) * 0x1p-19f - 16;
        compare(p, q);
        // Force all five winners into the same AVX lane and reverse their order.
        for (unsigned i = 0; i < 5; ++i) {
            p[8 * i] = static_cast<float>(50 + i);
            q[8 * i] = static_cast<float>(50 - i);
        }
        compare(p, q);
        for (auto& x : p) x *= 100;
        for (auto& x : q) x *= 100;
        compare(p, q);
    }
}

void extremes() {
    for (const auto backend : backends) {
        std::vector<float> p(131072, -5000), q(p), zero(p.size());
        const auto flat = logit_metrics(p, zero, backend);
        near(flat.kl, 0);
        near(flat.js, 0);
        CHECK(flat.p.margin == 0 && flat.top1_match());
        for (std::size_t i = 0; i < 5; ++i) CHECK(flat.p.indices[i] == i);
        p.front() = q.back() = 5000;
        const auto l = logit_metrics(p, q, backend);
        near(l.kl, 10000);
        near(l.js, std::numbers::ln2);
        CHECK(!l.top1_match() && l.q.indices[0] == p.size() - 1);
        near(l.q.margin, 10000);
        near(logit_metrics(p, p, backend).js, 0);
        near(logit_metrics(p, zero, backend).kl, std::log(static_cast<double>(p.size())));
        const float high = std::numeric_limits<float>::max();
        const float a[]{high, -high, -high, -high}, b[]{-high, high, -high, -high};
        near(logit_metrics(a, b, backend).kl, 2.0 * high);
        near(vector_metrics(a, b, backend).max_abs, 2.0 * high);
        CHECK(std::isfinite(vector_metrics(a, b, backend).rmse));
        const float tail[]{0, -745, -740, -600, -720}, other[]{-5000, 0, -738, -1000, -900};
        const auto subnormal = logit_metrics(tail, other, backend);
        near(subnormal.js, std::numbers::ln2);
        near(subnormal.kl, 5000);
    }
}

void invalid_inputs() {
    std::array<float, 19> p{}, q{};
    for (const auto backend : backends) {
        rejects([&] { vector_metrics({}, {}, backend); });
        rejects([&] { logit_metrics({}, {}, backend); });
        rejects([&] { vector_metrics(p, Values(q).first(3), backend); });
        rejects([&] { logit_metrics(p, Values(q).first(3), backend); });
        for (float v : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
            for (auto& x : p) {
                x = v;
                rejects([&] { vector_metrics(p, q, backend); });
                rejects([&] { vector_metrics(q, p, backend); });
                rejects([&] { logit_metrics(p, q, backend); });
                rejects([&] { logit_metrics(q, p, backend); });
                x = 0;
            }
        }
    }
}

void dispatch() {
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    if (avx2_available()) {
        CHECK(resolve_backend(Backend::Auto) == Backend::AVX2);
        CHECK(resolve_backend(Backend::AVX2) == Backend::AVX2);
    } else {
        CHECK(resolve_backend(Backend::Auto) == Backend::Scalar);
        rejects([] { resolve_backend(Backend::AVX2); });
    }
    rejects([] { resolve_backend(static_cast<Backend>(777)); });
}

#ifdef FPVERIFY_HAS_AVX2
void exp_accuracy() {
    double worst = 0;
    for (int i = 0; i < 720000; i += 4) {
        float x[4];
        double result[4];
        for (int j = 0; j < 4; ++j) x[j] = -static_cast<float>(i + j) / 1024.0f;
        detail::exp_avx2(x, result);
        for (int j = 0; j < 4; ++j) {
            const double reference = std::exp(static_cast<double>(x[j]));
            const double relative = std::abs(result[j] / reference - 1);
            CHECK(relative < 1e-6);
            worst = std::max(worst, relative);
        }
    }
    std::cout << "Maximum sampled relative error " << worst << '\n';
}
#endif

} // namespace
} // namespace test

int main(int argc, char** argv) {
    using namespace test;
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    try {
        if (name == "vector_reference") vector_reference();
        else if (name == "logit_reference") logit_reference();
        else if (name == "full_vocabulary") full_vocabulary();
        else if (name == "parity") {
            if (!avx2_available()) return 77;
            parity();
        }
        else if (name == "extremes") extremes();
        else if (name == "invalid_inputs") invalid_inputs();
        else if (name == "dispatch") dispatch();
        else if (name == "ties_flip") ties_flip();
        else if (name == "dump_fp32") dump_roundtrip(Precision::FP32);
        else if (name == "dump_fp16") dump_roundtrip(Precision::FP16);
        else if (name == "dump_bf16") dump_roundtrip(Precision::BF16);
        else if (name == "dump_errors") dump_errors();
        else if (name == "json") json();
        else if (name == "fixture") fixture();
#ifdef FPVERIFY_HAS_AVX2
        else if (name == "exp_accuracy") {
            if (!avx2_available()) return 77;
            exp_accuracy();
        }
#endif
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << name << " failed: " << e.what() << '\n';
        return 1;
    }
}
