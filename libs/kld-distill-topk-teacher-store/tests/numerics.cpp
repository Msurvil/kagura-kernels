// SPDX-License-Identifier: MIT
#include "test.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>

namespace test {
using namespace kld;

bool identical(double x, double y) {
    return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
}

void backend_parity() {
    for (auto n : {64u, 65u, 71u, 316u, 8193u, 131072u}) {
        auto z = logits(n, 0.25);
        for (std::size_t i = 3; i < n; i += 109)
            z[i] = -static_cast<float>(690 + (i % 100));
        const auto r = make_record(logits(n, 1.0));
        std::vector<double> a(n), b(n);
        for (const auto tail : {Tail::Lumped, Tail::Uniform}) {
            for (double t : {1.0, 0.03, 2.25}) {
                const double scalar_loss = distill(r, z, a, {t, tail, Backend::Scalar});
                const double automatic = distill(r, z, b, {t, tail});
                CHECK(identical(scalar_loss, automatic));
                CHECK(std::equal(a.begin(), a.end(), b.begin(), identical));
                if (!avx2_available()) {
                    rejects<std::runtime_error>([&] { distill(r, z, b, {t, tail, Backend::AVX2}); });
                    continue;
                }
                const double simd = distill(r, z, b, {t, tail, Backend::AVX2});
                CHECK(identical(scalar_loss, simd));
                CHECK(std::equal(a.begin(), a.end(), b.begin(), identical));
            }
        }
        if (n > top_k && avx2_available()) {
            z.resize(65);
            a.resize(65);
            b.resize(65);
            const auto x = distill_buckets(r, n, z, a, {1.6, Tail::Lumped, Backend::Scalar});
            const auto y = distill_buckets(r, n, z, b, {1.6, Tail::Lumped, Backend::AVX2});
            CHECK(identical(x, y));
            CHECK(std::equal(a.begin(), a.end(), b.begin(), identical));
        }
    }
}

void gradient() {
    constexpr std::uint32_t vocab = 113;
    const auto r = make_record(logits(vocab, 3.25));
    double worst = 0;
    for (bool compact : {false, true}) {
        for (auto mode : {Tail::Lumped, Tail::Uniform}) {
            if (compact && mode == Tail::Uniform) continue;
            auto z = logits(compact ? 65 : vocab, -1.0);
            // Dyadic perturbations and inputs make both steps exactly representable.
            for (auto& x : z) x = std::round(x * 256) / 256;
            std::vector<double> exact(z.size()), scratch(z.size());
            for (double t : {0.75, 1.0, 2.5}) {
                auto evaluate = [&](std::span<double> out) {
                    return compact ? distill_buckets(r, vocab, z, out, {t, mode})
                                   : distill(r, z, out, {t, mode});
                };
                evaluate(exact);
                CHECK(std::abs(std::accumulate(exact.begin(), exact.end(), 0.0)) < 1e-13);
                constexpr float h = 0x1p-13f;
                for (std::size_t i = 0; i < z.size(); ++i) {
                    const float x = z[i];
                    z[i] = x + h;
                    const double plus = evaluate(scratch);
                    z[i] = x - h;
                    const double minus = evaluate(scratch);
                    z[i] = x;
                    const double estimate = (plus - minus) / (2.0 * h);
                    CHECK(exact[i] != 0);
                    const double relative = std::abs((estimate - exact[i]) / exact[i]);
                    CHECK(std::isfinite(relative));
                    worst = std::max(worst, relative);
                }
            }
        }
    }
    std::cout << "worst relative gradient error " << worst << '\n';
    CHECK(worst < 1e-3);
}

void temperature() {
    constexpr std::uint32_t n = 192;
    auto z = logits(n, 2.0);
    auto r = make_record(logits(n, 0.75));
    auto cold = probabilities(r, n, 0.3);
    auto warm = probabilities(r, n, 3.0);
    CHECK(cold[0] > warm[0]);
    CHECK(cold.back() < warm.back());
    std::vector<double> a(n), b(n);
    const auto loss = distill(r, z, a, {2.0});
    double sum = 0;
    for (float x : z) sum += std::exp(static_cast<double>(x));
    for (auto& x : z) x = static_cast<float>(x - std::log(sum));
    CHECK(std::abs(distill(r, z, b, {2.0}) - loss) < 1e-7);
    for (std::size_t i = 0; i < n; ++i) CHECK(std::abs(a[i] - b[i]) < 1e-8);

    std::array<Record, 2> batch{r, make_record(logits(n, 3.0))};
    std::vector<float> scores = logits(n * 2, 1.0);
    std::vector<double> g(n * 2);
    const double l1 = distill(batch[0], std::span(scores).first(n), a, {0.8});
    const double l2 = distill(batch[1], std::span(scores).last(n), b, {0.8});
    CHECK(distill_batch(batch, n, scores, g, {0.8}) == l1 + l2);
    CHECK(std::equal(a.begin(), a.end(), g.begin()));
    CHECK(std::equal(b.begin(), b.end(), g.begin() + n));
    rejects([&] { distill_batch(batch, n + 1, scores, g); });
    CHECK(distill_batch({}, n, {}, {}) == 0);
}

void extremes() {
    constexpr std::uint32_t n = 129;
    const auto r = make_record(std::vector<float>(n, 0.0f));
    std::vector<float> z(n, -10000);
    z[0] = 10000;
    std::vector<double> g(n);
    const auto loss = distill(r, z, g);
    CHECK(loss > 19000 && loss < 20000);
    // The global student tail mass rounds to zero, but its gradient is nonzero.
    CHECK(std::abs(g.back() + r.tail_prob / static_cast<double>(n - top_k)) < 1e-14);
    const auto limit = std::numeric_limits<float>::max();
    z[0] = limit;
    z.back() = -limit;
    std::vector<float> peaked(n, -65504.0f);
    peaked[7] = 65504.0f;
    const auto sharp = make_record(peaked);
    CHECK(sharp.tail_prob == 0);
    for (const auto& teacher : {sharp, r}) {
        for (double t : {1.0, 1e-30, 1e30}) {
            for (auto mode : {Tail::Lumped, Tail::Uniform}) {
                const double kl = distill(teacher, z, g, {t, mode});
                CHECK(std::isfinite(kl) && kl >= 0);
                for (double x : g) CHECK(std::isfinite(x));
            }
        }
    }
    z[96] = std::numeric_limits<float>::infinity();
    rejects([&] { distill(r, z, g); });
    z[96] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { distill(r, z, g); });
    z.resize(65);
    g.resize(65);
    CHECK(std::isfinite(distill_buckets(sharp, n, z, g, {1e-20})));
    for (double x : g) CHECK(std::isfinite(x));
}

// Independent, fully materialized distributions. This deliberately uses
// ordinary exponentiation and long double on modest inputs.
void reference() {
    for (auto n : {64u, 65u, 143u, 1025u}) {
        const auto r = make_record(logits(n, 1.0));
        auto z = logits(n, 3.15);
        std::vector<double> g(n);
        if (n > top_k) {
            std::array<float, top_k + 1> buckets{};
            Distribution bucket_grad{};
            std::vector<bool> selected(n);
            for (std::size_t i = 0; i < top_k; ++i) {
                selected[r.top[i].token_id] = true;
                buckets[i] = z[r.top[i].token_id];
            }
            double omitted = 0;
            for (std::size_t i = 0; i < n; ++i)
                if (!selected[i]) omitted += std::exp(static_cast<double>(z[i]));
            buckets.back() = static_cast<float>(std::log(omitted));
            const double dense = distill(r, z, g);
            const double compact = distill_buckets(r, n, buckets, bucket_grad);
            CHECK(std::abs(dense - compact) < 2e-7);
            double tail_gradient = 0;
            for (std::size_t i = 0; i < n; ++i)
                if (!selected[i]) tail_gradient += g[i];
            CHECK(std::abs(tail_gradient - bucket_grad.back()) < 1e-7);
            for (std::size_t i = 0; i < top_k; ++i)
                CHECK(std::abs(g[r.top[i].token_id] - bucket_grad[i]) < 1e-7);
        }
        for (double t : {0.48, 1.0, 2.25}) {
            std::vector<long double> p(n), q(n);
            std::vector<bool> kept(n);
            long double sum = 0;
            for (auto e : r.top) {
                kept[e.token_id] = true;
                sum += p[e.token_id] = std::exp(static_cast<long double>(from_fp16(e.fp16_logit)));
            }
            for (std::size_t i = 0; i < n; ++i) {
                const long double pi = kept[i] ? p[i] * (1.0L - r.tail_prob) / sum
                                              : static_cast<long double>(r.tail_prob) / (n - top_k);
                p[i] = std::pow(pi, 1.0L / t);
                q[i] = std::exp(static_cast<long double>(z[i]) / t);
            }
            const auto ps = std::accumulate(p.begin(), p.end(), 0.0L);
            const auto qs = std::accumulate(q.begin(), q.end(), 0.0L);
            long double pt = 0, qt = 0, head = 0, tail = 0;
            for (std::size_t i = 0; i < n; ++i) {
                p[i] /= ps;
                q[i] /= qs;
                if (kept[i]) head += p[i] * std::log(p[i] / q[i]);
                else {
                    pt += p[i];
                    qt += q[i];
                    tail += p[i] * std::log(p[i] / q[i]);
                }
            }
            for (auto mode : {Tail::Lumped, Tail::Uniform}) {
                const auto expected = head + (mode == Tail::Uniform ? tail :
                    (pt > 0 ? pt * std::log(pt / qt) : 0.0L));
                CHECK(std::abs(distill(r, z, g, {t, mode}) - expected) < 2e-13L);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto target = kept[i] || mode == Tail::Uniform ? p[i] : pt * q[i] / qt;
                    CHECK(std::abs(g[i] - (q[i] - target) / t) < 2e-14L);
                }
            }
        }
    }
}
} // namespace test
