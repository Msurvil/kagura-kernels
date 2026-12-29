// SPDX-License-Identifier: MIT
#include "quant_calibration_stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace qcs;
using Values = std::vector<float>;
using Samples = std::span<const float>;
using enum QuantTarget;

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " + #__VA_ARGS__); } while (false)

template<class Exception = std::invalid_argument, class F>
void expect_throw(F f) {
    try { f(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("expected exception");
}

constexpr auto inf = std::numeric_limits<float>::infinity();
constexpr auto nan_value = std::numeric_limits<float>::quiet_NaN();

void observers() {
    const Values x{1, 2, -4, -2, 9, 3, -6, 0, -7, 8, 1, 5, 0, -1, 2};
    AbsMaxObserver tensor;
    tensor.update({});
    CHECK(tensor.stats()[0] == RangeStats{});
    tensor.update(Samples(x).first(3));
    tensor.update(Samples(x).subspan(3));
    CHECK(tensor.stats()[0] == RangeStats{15, -7, 9, 9});
    auto channel = AbsMaxObserver::per_channel(5);
    channel.update(x);
    CHECK(channel.stats()[0] == RangeStats{3, 1, 3, 3});
    CHECK(channel.stats()[3] == RangeStats{3, -7, -1, 7});
    auto group = AbsMaxObserver::per_group(5, 2);
    group.update(x);
    CHECK(group.stats().size() == 3);
    CHECK(group.stats()[0] == RangeStats{6, -6, 5, 6});
    CHECK(group.stats()[1] == RangeStats{6, -7, 0, 7});
    CHECK(group.stats()[2] == RangeStats{3, 2, 9, 9});
    for (auto whole : {tensor, channel, group}) {
        auto a = whole;
        a.reset();
        auto b = a;
        auto c = a;
        a.update(Samples(x).first(5));
        b.update(Samples(x).subspan(5, 5));
        c.update(Samples(x).last(5));
        auto left = a;
        left.merge(b);
        left.merge(c);
        b.merge(c);
        a.merge(b);
        CHECK(std::ranges::equal(left.stats(), whole.stats()));
        CHECK(std::ranges::equal(a.stats(), whole.stats()));
    }
    expect_throw([&] { channel.update(Samples(x).first(4)); });
    expect_throw([&] { channel.update(Values{0, 1, 3, nan_value, -1}); });
    CHECK(channel.stats()[0].count == 3);
    expect_throw([&] { tensor.merge(channel); });
    expect_throw([] { AbsMaxObserver::per_group(3, 0); });
    expect_throw([] { AbsMaxObserver::per_channel(0); });
    tensor.reset();
    tensor.update(Values(10, 0));
    CHECK(tensor.stats()[0] == RangeStats{10, 0, 0, 0});
}

void histogram() {
    HistogramObserver h;
    expect_throw<std::logic_error>([&] { (void)h.quantile(0.99); });
    Values x(10000);
    std::iota(x.begin(), x.end(), 1.0f);
    for (std::size_t i = 0; i < x.size(); i += 2) x[i] = -x[i];
    std::shuffle(x.begin(), x.end(), std::mt19937{17});
    h.update(x);
    CHECK(h.bins().size() == 2048);
    CHECK(h.quantile(0) == 1);
    CHECK(h.quantile(0.99) == 9900);
    CHECK(h.quantile(0.999) == 9990);
    CHECK(h.quantile(0.9999) == 9999);
    CHECK(h.quantile(1) == 10000);
    CHECK(h.bin_upper_quantile(0.999) >= 9990);
    CHECK(h.bin_upper_quantile(0.999) <= 9990 + h.bin_width());
    expect_throw([&] { (void)h.quantile(1.1); });
    expect_throw([&] { (void)h.quantile(nan_value); });
    expect_throw([&] { (void)h.kl_threshold(0); });
    expect_throw([&] { h.update(Values{1, -inf}); });
    CHECK(h.count() == x.size());

    for (const auto mode : {HistogramMode::Exact, HistogramMode::BinsOnly}) {
        HistogramObserver whole(mode), a(mode), b(mode), c(mode), stream(mode);
        const Values first{0, -0.0f, 0};
        const Values second{1e-30f, -0.5f, 0.005f, 0.25f, 1, -1.5f};
        const Values third{1, -3, 4, 0.0625f, 64, -31.999f};
        Values all;
        for (const auto& chunk : {first, second, third}) {
            stream.update(chunk);
            all.insert(all.end(), chunk.begin(), chunk.end());
        }
        whole.update(all);
        a.update(first);
        b.update(second);
        c.update(third);
        auto left = a;
        left.merge(b);
        left.merge(c);
        c.merge(b);
        a.merge(c);
        for (const auto* merged : {&a, &left, &stream}) {
            CHECK(merged->count() == all.size());
            CHECK(merged->bins() == whole.bins());
            CHECK(merged->bin_width() == whole.bin_width());
            CHECK(merged->absmax() == 64);
            if (mode == HistogramMode::Exact) CHECK(merged->quantile(0.8) == whole.quantile(0.8));
        }
        whole.merge(whole);
        CHECK(whole.count() == 2 * all.size());
        whole.reset();
        CHECK(whole.count() == 0 && whole.absmax() == 0);
        whole.update(Values{std::numeric_limits<float>::denorm_min()});
        whole.update(Values{std::numeric_limits<float>::max()});
        CHECK(whole.bins()[0] == 1 && whole.bins().back() == 1);
    }

    HistogramObserver bounded(HistogramMode::BinsOnly);
    expect_throw([&] { bounded.merge(h); });
    bounded.update(Values(100, 0));
    CHECK(bounded.kl_threshold() == 0 && bounded.bin_upper_quantile(1) == 0);
    expect_throw<std::logic_error>([&] { (void)bounded.quantile(0.99); });
    bounded.reset();
    // At 512 the 128 buckets exactly match runs of four equal frequencies.
    // Keeping the lone outlier forces buckets to mix high and low counts.
    Values tail;
    for (int i = 0; i < 512; ++i) {
        tail.insert(tail.end(), (i / 4) % 2 ? 128U : 16U, static_cast<float>(i));
    }
    tail.push_back(1536);
    bounded.update(tail);
    CHECK(bounded.kl_threshold() == 512);
    CHECK(bounded.kl_threshold(8) == bounded.absmax());
    CHECK(bounded.kl_threshold(2048) == bounded.absmax());
}

Values reconstruct(Samples x, QuantizationParams params) {
    Values result;
    result.reserve(x.size());
    for (float v : x) result.push_back(static_cast<float>(params.reconstruct(v)));
    return result;
}

double loss(Samples x, QuantizationParams params) {
    return compute_quant_error(x, reconstruct(x, params)).mse;
}

void solvers() {
    const auto integer = make_symmetric_scale(7, INT4);
    CHECK(integer.reconstruct(-9) == -7 && integer.reconstruct(0.5) == 1);
    const auto affine = make_asymmetric_scale(-2, 13, INT4);
    CHECK(affine.scale == 1 && affine.zero_point == 2);
    CHECK(affine.reconstruct(-3) == -2 && affine.reconstruct(15) == 13);
    const auto fp = make_symmetric_scale(448, FP8_E4M3);
    CHECK(fp.reconstruct(-500) == -448);
    CHECK(fp.reconstruct(1.0625) == 1 && fp.reconstruct(1.1875) == 1.25);
    CHECK(fp.reconstruct(1.0 / 1024) == 0);
    CHECK(fp.reconstruct(3.0 / 1024) == 1.0 / 256);
    CHECK(fp.reconstruct(-0.015625) == -0.015625);
    CHECK(fp.reconstruct(432) == 448);
    const auto shifted = make_asymmetric_scale(-192, 704, FP8_E4M3);
    CHECK(shifted.zero_point == -256 && shifted.scale == 1);
    CHECK(shifted.reconstruct(0) == 0 && shifted.reconstruct(704) == 704);
    const Values cluster{0, 100, 101, 102, 103, 104, 105, 106};
    const auto cluster_scale = solve_mse_scale_asymmetric(cluster, FP8_E4M3);
    CHECK(cluster_scale.zero_point != 0 && cluster_scale.reconstruct(0) == 0);
    CHECK(loss(cluster, cluster_scale) < loss(cluster, solve_mse_scale_symmetric(cluster, FP8_E4M3)));

    Values skewed;
    for (int i = -20; i <= 300; ++i) skewed.push_back(static_cast<float>(i) / 64);
    HistogramObserver h(HistogramMode::BinsOnly);
    h.update(skewed);
    for (const auto t : {INT4, INT8, FP8_E4M3}) {
        for (float value : {0.0f, -3.0f, 5.25f}) {
            const Values constant(128, value);
            for (auto p : {solve_mse_scale_symmetric(constant, t),
                           solve_mse_scale_asymmetric(constant, t)}) {
                CHECK(std::isfinite(p.scale) && p.scale > 0);
                CHECK(p.reconstruct(0) == 0 && loss(constant, p) == 0);
            }
        }
        const auto sym = solve_mse_scale_symmetric(skewed, t);
        const auto asym = solve_mse_scale_asymmetric(skewed, t);
        CHECK(!sym.asymmetric && asym.asymmetric);
        CHECK(loss(skewed, sym) <= loss(skewed, make_symmetric_scale(h.absmax(), t)));
        CHECK(loss(skewed, asym) <= loss(skewed, make_asymmetric_scale(-20.0 / 64, 300.0 / 64, t)));
        if (t != FP8_E4M3) CHECK(loss(skewed, asym) < loss(skewed, sym));
        CHECK(std::abs(loss(skewed, solve_mse_scale_symmetric(h, t)) - loss(skewed, sym)) < 0.001);
        // Compare to an independent finer sweep on the original samples.
        double reference = inf;
        for (int i = 1; i <= 1024; ++i) {
            const auto p = make_symmetric_scale(h.absmax() * (i / 1024.0), t);
            reference = std::min(reference, loss(skewed, p));
        }
        CHECK(loss(skewed, sym) <= 1.01 * reference + 1e-12);
    }
    expect_throw([] { (void)solve_mse_scale_symmetric(Samples{}, INT4); });
    expect_throw([] { (void)solve_mse_scale_asymmetric(Values{1, inf}, INT8); });
    expect_throw([] { (void)make_asymmetric_scale(2, -1, INT4); });
    expect_throw([] { (void)make_symmetric_scale(-1, INT8); });
    expect_throw<std::out_of_range>([] {
        (void)make_asymmetric_scale(0, std::numeric_limits<double>::denorm_min(), FP8_E4M3);
    });
}

void quality() {
    const auto error = compute_quant_error(Values{3, 4}, Values{3, 0});
    CHECK(error.mse == 8 && error.rmse == std::sqrt(8.0) && error.max_abs_err == 4);
    CHECK(std::abs(error.sqnr_db - 10 * std::log10(25.0 / 16)) < 1e-12);
    CHECK(error.cosine_similarity == 0.6);
    const auto zeros = compute_quant_error(Values{0}, Values{0});
    CHECK(zeros.sqnr_db == inf && zeros.cosine_similarity == 1);
    CHECK(compute_quant_error(Values{0}, Values{1}).sqnr_db == -inf);
    CHECK(compute_quant_error(Values{1}, Values{0}).cosine_similarity == 0);
    CHECK(compute_quant_error(Values{-1}, Values{1}).cosine_similarity == -1);
    expect_throw([] { (void)compute_quant_error({}, {}); });
    expect_throw([] { (void)compute_quant_error(Values{1, 2}, Values{1}); });
    expect_throw([] { (void)compute_quant_error(Values{1}, Values{nan_value}); });
}

void smoothquant() {
    // X is 3x4, W is 4x2. Statistics are taken along their shared dimension.
    const Values x{80, -1, 0.5f, 0, -71, -2, 0, 0, 3, 0.5f, -1, 0};
    const Values w{0.15f, -0.1f, 2, -3, 0, 0, 0, 0};
    const Values acts{80, 2, 1, 0}, weights{0.15f, 3, 0, 0};
    Values scales(4);
    compute_smoothquant_scales(acts, weights, 0.5, 1e-6, scales);
    CHECK(std::abs(scales[0] - std::sqrt(80.0 / weights[0])) < 1e-6);
    CHECK(scales[2] == 1000 && scales[3] == 1);
    double max_error = 0;
    double migrated_peak = 0;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 2; ++col) {
            float before = 0, after = 0;
            for (std::size_t j = 0; j < 4; ++j) {
                const auto a = x[row * 4 + j];
                const auto b = w[j * 2 + col];
                before += a * b;
                after += (a / scales[j]) * (b * scales[j]);
                migrated_peak = std::max(migrated_peak, std::abs(static_cast<double>(a) / scales[j]));
            }
            max_error = std::max(max_error, std::abs(static_cast<double>(before) - after));
        }
    }
    std::cout << "SmoothQuant max error " << max_error << ", peak 80 -> " << migrated_peak << '\n';
    CHECK(max_error < 1e-5 && migrated_peak < 4);
    compute_smoothquant_scales(acts, weights, 1, 1e-6, scales);
    CHECK(scales[0] == 80 && scales[3] > 0);
    compute_smoothquant_scales(acts, weights, 0, 1e-6, scales);
    CHECK(scales[2] == 1e6f);
    expect_throw([&] { compute_smoothquant_scales(acts, weights, -1, 1e-6, scales); });
    expect_throw([&] { compute_smoothquant_scales(acts, weights, 0.5, 0, scales); });
    expect_throw([&] { compute_smoothquant_scales(acts, {}, 0.5, 1e-6, scales); });
}

// Explicit Box-Muller transform keeps the fixture independent of the standard
// library's choice of normal_distribution algorithm.
Values gaussian(std::size_t n) {
    std::mt19937 gen(42);
    auto uniform = [&] { return (static_cast<double>(gen()) + 0.5) / 4294967296.0; };
    Values x(n);
    for (float& v : x) {
        const double radius = std::sqrt(-2 * std::log(uniform()));
        v = static_cast<float>(radius * std::cos(6.283185307179586 * uniform()));
    }
    return x;
}

void distributions() {
    constexpr std::size_t n = 1000000;
    constexpr std::size_t width = 1000;
    auto x = gaussian(n);
    for (std::size_t i = 0; i < n; i += width) x[i] *= 20;
    HistogramObserver samples, peaks;
    Values maxima;
    for (std::size_t i = 0; i < n; i += width) {
        const auto row = Samples(x).subspan(i, width);
        samples.update(row);
        AbsMaxObserver row_stats;
        row_stats.update(row);
        maxima.push_back(row_stats.stats()[0].absmax);
    }
    peaks.update(maxima);
    CHECK(samples.absmax() == peaks.absmax());
    for (const auto t : {INT4, INT8}) {
        auto sqnr = [&](QuantizationParams p) {
            return compute_quant_error(x, reconstruct(x, p)).sqnr_db;
        };
        const auto base = sqnr(make_symmetric_scale(samples.absmax(), t));
        const auto mse = sqnr(solve_mse_scale_symmetric(x, t));
        const auto affine = solve_mse_scale_asymmetric(x, t);
        CHECK(affine.asymmetric && sqnr(affine) > base);
        const auto pct = sqnr(make_symmetric_scale(samples.quantile(0.999), t));
        const auto peak_pct = sqnr(make_symmetric_scale(peaks.quantile(0.999), t));
        std::cout << (t == INT4 ? "INT4" : "INT8") << " AbsMax " << base << " MSE " << mse
                  << " sample P99.9 " << pct << " row peak P99.9 " << peak_pct << " dB\n";
        CHECK(mse > base);
        CHECK(peak_pct > base);
        // At INT8, saturating nearly the entire outlier component costs more
        // than finer rounding saves on the bulk of this distribution.
        if (t == INT4) CHECK(pct > base);
        else CHECK(pct < base);
    }

    // Two channels with 0.1% signed 20-sigma impulses across the tensor,
    // concentrated in one channel. Calibrate each channel on individual samples.
    auto channels = gaussian(2 * n);
    for (std::size_t i = 0; i < n; i += 500) {
        channels[i] = std::copysign(20.0f, channels[i]) + 0.5f * channels[i];
    }
    for (const auto t : {INT4, INT8}) {
        Values baseline, clipped, optimized;
        for (const auto part : {Samples(channels).first(n), Samples(channels).last(n)}) {
            HistogramObserver h;
            h.update(part);
            auto append = [&](Values& out, QuantizationParams params) {
                const auto y = reconstruct(part, params);
                out.insert(out.end(), y.begin(), y.end());
            };
            append(baseline, make_symmetric_scale(h.absmax(), t));
            append(clipped, make_symmetric_scale(h.quantile(0.999), t));
            append(optimized, solve_mse_scale_symmetric(part, t));
        }
        const auto base = compute_quant_error(channels, baseline).sqnr_db;
        const auto pct = compute_quant_error(channels, clipped).sqnr_db;
        const auto mse = compute_quant_error(channels, optimized).sqnr_db;
        std::cout << (t == INT4 ? "INT4" : "INT8") << " channel AbsMax " << base
                  << " MSE " << mse << " P99.9 " << pct << " dB\n";
        CHECK(pct > base && mse > base);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view suite = argc == 2 ? argv[1] : "";
        if (suite == "observers") observers();
        else if (suite == "histogram") histogram();
        else if (suite == "solvers") solvers();
        else if (suite == "quality") quality();
        else if (suite == "smoothquant") smoothquant();
        else if (suite == "distributions") distributions();
        else throw std::invalid_argument("unknown test suite");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
