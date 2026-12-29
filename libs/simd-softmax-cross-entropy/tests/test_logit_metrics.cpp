// SPDX-License-Identifier: MIT
#include "simd_softmax_cross_entropy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace simd_ce;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        throw std::runtime_error("failed check at line " + std::to_string(where.line()));
    }
}

void near(double got, double expected, double abs = 1e-12, double rel = 1e-12,
          std::source_location where = std::source_location::current()) {
    if (!(std::abs(got - expected) <= abs + rel * std::abs(expected))) {
        std::cerr << std::setprecision(17) << "got " << got << ", expected " << expected << '\n';
        check(false, where);
    }
}

template<class Exception, class Function>
void throws(Function&& fn, std::source_location where = std::source_location::current()) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    check(false, where);
}

void check_metrics(const LogitMetrics& got, const LogitMetrics& expected) {
    check(got.kl_ref_cand >= 0 && got.kl_cand_ref >= 0);
    check(got.js_divergence >= 0 && got.js_divergence <= std::numbers::ln2);
    near(got.kl_ref_cand, expected.kl_ref_cand, 1e-14, 2e-11);
    near(got.kl_cand_ref, expected.kl_cand_ref, 1e-14, 2e-11);
    near(got.js_divergence, expected.js_divergence, 1e-14, 2e-11);
    near(got.max_abs_diff, expected.max_abs_diff, 0, 0);
    near(got.rmse, expected.rmse);
    near(got.cosine_similarity, expected.cosine_similarity, 2e-12);
    check(got.top1_match == expected.top1_match);
    check(got.top5_overlap == expected.top5_overlap);
}

// Independent reference using two-pass normalization and textbook formulas.
// Reference rows here have moderate dynamic range, so p and q stay positive.
std::vector<long double> log_probs(const float* data, std::size_t n) {
    const long double peak = *std::max_element(data, data + n);
    // Compensate the reference sum even where long double is binary64.
    long double total = 0, error = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const long double weight = std::exp(data[i] - peak) - error;
        const long double next = total + weight;
        error = (next - total) - weight;
        total = next;
    }
    std::vector<long double> out(n);
    const long double log_sum = std::log(total);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (data[i] - peak) - log_sum;
    }
    return out;
}

std::array<std::size_t, 5> best_five(const float* data, std::size_t n) {
    std::vector<std::size_t> ids(n);
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [data](auto a, auto b) {
        return data[a] == data[b] ? a < b : data[a] > data[b];
    });
    return {ids[0], ids[1], ids[2], ids[3], ids[4]};
}

LogitMetrics reference(const float* x, const float* y, std::size_t n) {
    const auto lp = log_probs(x, n);
    const auto lq = log_probs(y, n);
    long double forward = 0, reverse = 0, js = 0, xx = 0, yy = 0, xy = 0, squared = 0, max_diff = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const long double p = std::exp(lp[i]), q = std::exp(lq[i]);
        const long double lm = std::log((p + q) / 2);
        forward += p * (lp[i] - lq[i]);
        reverse += q * (lq[i] - lp[i]);
        js += (p * (lp[i] - lm) + q * (lq[i] - lm)) / 2;
        const long double a = x[i], b = y[i];
        xx += a * a;
        yy += b * b;
        xy += a * b;
        squared += (a - b) * (a - b);
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    const auto left = best_five(x, n);
    const auto right = best_five(y, n);
    int common = 0;
    for (auto id : left) {
        common += std::find(right.begin(), right.end(), id) != right.end();
    }
    return {static_cast<double>(forward), static_cast<double>(reverse), static_cast<double>(js),
            static_cast<double>(max_diff), static_cast<double>(std::sqrt(squared / n)),
            static_cast<double>(xy / std::sqrt(xx * yy)), left[0] == right[0], common / 5.0};
}

void parity(std::size_t n) {
    check(n >= 5);
    std::mt19937 gen(9421);
    std::vector<float> a(n + 1), b(n + 1), shifted(n), output(n), scratch(n * 2);
    // Offset the pointers to exercise unaligned reads up to the allocation boundary.
    float* x = a.data() + 1;
    float* y = b.data() + 1;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(static_cast<int>(gen() % 8193) - 4096) / 512;
        shifted[i] = x[i] + 2048;  // exactly representable translation
        y[i] = std::round(x[i] * 8) / 8;
    }
    const auto logs = log_probs(x, n);
    const auto quantized = reference(x, y, n);
    const auto scalar = compare_logit_distributions(x, y, n, Backend::Scalar);
    for (auto backend : {Backend::Scalar, Backend::AVX2}) {
        log_softmax_fp32(x, output.data(), n, backend);
        std::vector<float> inplace = shifted;
        log_softmax_fp32(inplace.data(), inplace.data(), n, backend);
        double mass = 0;
        for (std::size_t i = 0; i < n; ++i) {
            near(output[i], static_cast<double>(logs[i]), 1e-7, 6e-8);
            check(inplace[i] == output[i]);
            mass += std::exp(static_cast<double>(output[i]));
        }
        near(mass, 1, 5e-7);
        for (auto t : {std::size_t{0}, n / 2, n - 1}) {
            const auto target = static_cast<std::int64_t>(t);
            const double loss = cross_entropy_token(x, n, target, {}, backend);
            near(loss, -static_cast<double>(logs[t]));
            check(static_cast<float>(loss) == -output[t]);
        }
        const auto candidate = compare_logit_distributions(x, y, n, backend);
        check_metrics(candidate, quantized);
        check_metrics(candidate, scalar);
        check_metrics(compare_logit_distributions(x, y, n, backend, scratch), candidate);
        const auto same = compare_logit_distributions(x, x, n, backend);
        check_metrics(same, {0, 0, 0, 0, 0, 1, true, 1});
        check(same.kl_ref_cand == 0 && same.kl_cand_ref == 0 && same.js_divergence == 0);
        const auto translated = compare_logit_distributions(x, shifted.data(), n, backend);
        check(translated.kl_ref_cand == 0 && translated.js_divergence == 0);
        check(translated.rmse == 2048);
    }
    // Independent rows exercise the entire ratio range and both KL directions.
    for (std::size_t i = 0; i < n; ++i) {
        y[i] = static_cast<float>(static_cast<int>(gen() % 6001) - 3000) / 256;
    }
    const auto different = reference(x, y, n);
    check_metrics(compare_logit_distributions(x, y, n, Backend::Scalar), different);
    check_metrics(compare_logit_distributions(x, y, n, Backend::AVX2), different);
}

void invariants(Backend backend) {
    const float zeros[9]{};
    float output[9]{};
    const float x[] = {10000, -10000, -10000, -10000, -10000, -10000, -10000, -10000, -10000};
    const float y[] = {-10000, 10000, -10000, -10000, -10000, -10000, -10000, -10000, -10000};
    for (std::size_t n = 1; n <= 9; ++n) {
        log_softmax_fp32(x, output, n, backend);
        check(output[0] == 0);
        near(cross_entropy_token(zeros, n, 0, {}, backend), std::log(static_cast<double>(n)));
        check_metrics(compare_logit_distributions(zeros, zeros, n, backend), {0, 0, 0, 0, 0, 1, true, 1});
        if (n > 1) {
            check(output[n - 1] == -20000);
            check(cross_entropy_token(x, n, 1, {}, backend) == 20000);
            const auto d = compare_logit_distributions(x, y, n, backend);
            near(d.kl_ref_cand, 20000);
            near(d.kl_cand_ref, 20000);
            near(d.js_divergence, std::numbers::ln2);
            check(!d.top1_match && d.top5_overlap == 1);
        }
    }

    const float ranked[] = {10, 9, 8, 7, 6, 5, 4, 3};
    const float ties[] = {0, 0, 8, 8, 8, 8, 8, 8};
    check_metrics(compare_logit_distributions(ranked, ties, 8, backend), reference(ranked, ties, 8));
    const auto cosine_zero = compare_logit_distributions(zeros, ranked, 8, backend);
    check(cosine_zero.cosine_similarity == 0 && cosine_zero.top1_match);
    const float opposite[] = {-10, -9, -8, -7, -6, -5, -4, -3};
    near(compare_logit_distributions(ranked, opposite, 8, backend).cosine_similarity, -1);

    // The winning loss is much smaller than an ulp at one.
    const float confident[] = {0, -40, -40, -40, -40, -40, -40, -40};
    near(cross_entropy_token(confident, 8, 0, {}, backend), std::log1p(7 * std::exp(-40.0)), 0, 1e-14);
    // Exercise range reduction and subnormal weights in the same SIMD lane.
    for (float gap : {0.34f, 0.35f, 3.0f, 80.0f, 708.0f, 720.0f, 745.0f, 750.0f}) {
        const float row[] = {0, -10000, -10000, -10000, -gap, -10000, -10000, -10000};
        near(cross_entropy_token(row, 8, 0, {}, backend), std::log1p(std::exp(-static_cast<double>(gap))),
             std::numeric_limits<double>::denorm_min(), 1e-14);
    }
    constexpr float eps = 1e-8f;
    const float almost[] = {eps, -eps, eps, -eps, eps, -eps, eps, -eps};
    const auto tiny = compare_logit_distributions(zeros, almost, 8, backend);
    const double square = static_cast<double>(eps) * eps;
    near(tiny.kl_ref_cand, square / 2, 0, 1e-7);
    near(tiny.kl_cand_ref, square / 2, 0, 1e-7);
    near(tiny.js_divergence, square / 8, 0, 1e-7);

    const float large = std::numeric_limits<float>::max();
    const float huge[] = {large, -large, large, -large};
    const float flipped[] = {-large, large, -large, large};
    log_softmax_fp32(huge, output, 4, backend);
    near(output[0], -std::numbers::ln2, 1e-7);
    check(output[1] == -std::numeric_limits<float>::infinity());
    near(cross_entropy_token(huge, 4, 0, {}, backend), std::numbers::ln2);
    near(cross_entropy_token(huge, 4, 1, {}, backend), 2.0 * large);
    check_metrics(compare_logit_distributions(huge, flipped, 4, backend),
                  {2.0 * large, 2.0 * large, std::numbers::ln2, 2.0 * large, 2.0 * large, -1, false, 1});

    throws<std::invalid_argument>([&] { log_softmax_fp32(x, output, 0, backend); });
    throws<std::invalid_argument>([&] { log_softmax_fp32(x, nullptr, 1, backend); });
    throws<std::invalid_argument>([&] { (void)compare_logit_distributions(nullptr, x, 1, backend); });
    throws<std::invalid_argument>([&] { (void)compare_logit_distributions(x, y, 5, backend, output); });
    throws<std::out_of_range>([&] { (void)cross_entropy_token(x, 9, -1, {}, backend); });
    throws<std::out_of_range>([&] { (void)cross_entropy_token(x, 9, 9, {}, backend); });
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        for (int index : {0, 5, 8}) {
            float row[9]{};
            row[index] = invalid;
            throws<std::invalid_argument>([&] { (void)cross_entropy_token(row, 9, 0, {}, backend); });
        }
    }
}

void accumulation() {
    PplAccumulator acc;
    check(std::isnan(acc.mean_nll()) && std::isnan(acc.perplexity()) && std::isnan(acc.bits_per_byte()));
    const float uniform[4]{};
    check(cross_entropy_token(uniform, 4, -100, -100) == 0);
    check(!acc.add_token(uniform, 4, -100, 10, -100));
    check(!acc.add_token(uniform, 4, 1, 10, 1));
    check(acc.add_token(uniform, 4, 2, 3));
    near(acc.perplexity(), 4);
    acc.add_nll(std::log(16.0), 1);
    check(acc.token_count() == 2 && acc.byte_count() == 4);
    near(acc.total_nll(), std::log(64.0));
    near(acc.mean_nll(), std::log(8.0));
    near(acc.perplexity(), 8);
    near(acc.bits_per_byte(), 1.5);
    throws<std::invalid_argument>([&] { acc.add_nll(-1); });
    throws<std::invalid_argument>([&] { acc.add_nll(std::numeric_limits<double>::infinity()); });
    throws<std::overflow_error>([&] { acc.add_nll(0, std::numeric_limits<std::uint64_t>::max()); });
    check(acc.token_count() == 2 && acc.byte_count() == 4);
    PplAccumulator overflow;
    overflow.add_nll(std::numeric_limits<double>::max());
    throws<std::overflow_error>([&] { overflow.add_nll(std::numeric_limits<double>::max()); });
    check(overflow.token_count() == 1 && std::isfinite(overflow.total_nll()));
    PplAccumulator stream;
    stream.add_nll(1e16);
    for (int i = 0; i < 100000; ++i) {
        stream.add_nll(0.125);
    }
    check(stream.total_nll() == 1e16 + 12500);
    check(std::isnan(stream.bits_per_byte()) && std::isinf(stream.perplexity()));
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2);
        check(selected_backend(Backend::Scalar) == Backend::Scalar);
        check(selected_backend() == selected_backend(Backend::AVX2));
        std::cout << "Auto selects " << (selected_backend() == Backend::AVX2 ? "AVX2+FMA" : "Scalar") << '\n';
        const std::string test(argv[1]);
        if (test == "invariants") {
            invariants(Backend::Scalar);
            invariants(Backend::AVX2);
        } else if (test == "accumulation") {
            accumulation();
        } else {
            parity(std::stoul(test));
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
