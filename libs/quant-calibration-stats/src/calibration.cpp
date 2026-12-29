// SPDX-License-Identifier: MIT
#include "quant_calibration_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qcs {
namespace {

constexpr auto fp8 = QuantTarget::FP8_E4M3;

double positive_limit(QuantTarget target) {
    switch (target) {
    case QuantTarget::INT8: return 127;
    case QuantTarget::INT4: return 7;
    case fp8: return 448;
    }
    throw std::invalid_argument("unknown quantization target");
}

double step_size(double min, double max, double levels) {
    if (min == max) return 1;
    const double span = max - min;
    const double step = std::isfinite(span) ? span / levels : max / levels - min / levels;
    if (step == 0) throw std::out_of_range("scale is below double precision");
    return step;
}

// E4M3FN has three fraction bits, minimum normal 2^-6 and maximum 448.
// Work in positive magnitudes and explicitly break halfway ties to even.
double round_fp8(double value) {
    const double mag = std::min(std::abs(value), 448.0);
    const int exponent = mag < 0.015625 ? -6 : std::ilogb(mag);
    const double step = std::ldexp(1.0, exponent - 3);
    const double units = mag / step;
    double whole = std::floor(units);
    const double fraction = units - whole;
    if (fraction > 0.5 || (fraction == 0.5 && static_cast<int>(whole) % 2)) ++whole;
    return std::copysign(whole * step, value);
}

// Precompute bounds in units relative to the code for real zero.
struct Quantizer {
    explicit Quantizer(QuantizationParams params)
        : p(params), limit(positive_limit(p.target)),
          low(p.asymmetric ? -p.zero_point : -limit),
          high(p.asymmetric ? 2 * limit + 1 - p.zero_point : limit) {}

    double units(double value) const {
        const double scaled = value / p.scale;
        if (p.target == fp8) return round_fp8(scaled + p.zero_point) - p.zero_point;
        return std::clamp(std::round(scaled), low, high);
    }

    QuantizationParams p;
    double limit;
    double low;
    double high;
};

struct Point {
    double value{};
    double weight{};
};

// For large matrices, aggregate samples by their mean in a narrow signed
// interval. Within a single quantizer cell the omitted variance is constant.
std::vector<Point> distribution(std::span<const float> values, double peak) {
    constexpr std::size_t half = 8192;
    std::vector<Point> points;
    if (values.size() <= 2 * half) {
        points.reserve(values.size());
        for (float v : values) points.push_back({v, 1});
        return points;
    }

    points.resize(2 * half);
    const double factor = static_cast<double>(half) / peak;
    for (float v : values) {
        const auto index = std::min(half - 1, static_cast<std::size_t>(std::abs(v) * factor));
        auto& point = points[v < 0 ? index + half : index];
        point.value += v;
        ++point.weight;
    }
    std::erase_if(points, [](const Point& p) { return p.weight == 0; });
    for (auto& p : points) p.value /= p.weight;
    return points;
}

struct Search {
    std::span<const Point> points;
    QuantizationParams best;
    double loss = std::numeric_limits<double>::infinity();

    void consider(QuantizationParams candidate) {
        const Quantizer q(candidate);
        double sum = 0;
        for (const auto& p : points) {
            const double error = p.value - candidate.scale * q.units(p.value);
            sum += p.weight * error * error;
            if (sum >= loss) return;
        }
        best = candidate;
        loss = sum;
    }
};

// Search the full scale interval before refining around the best grid point.
// Rounding makes the objective non-unimodal, especially for low bit widths.
void search_scale(Search& search, QuantizationParams full) {
    constexpr int steps = 128;
    search.consider(full);
    for (int i = 1; i < steps; ++i) {
        auto trial = full;
        trial.scale *= static_cast<double>(i) / steps;
        search.consider(trial);
    }
    double step = full.scale / steps;
    for (int i = 0; i < 14 && search.loss > 0; ++i) {
        step *= 0.5;
        auto trial = search.best;
        trial.scale += step;
        search.consider(trial);
        trial.scale -= 2 * step;
        if (trial.scale > 0) search.consider(trial);
    }
}

// Sweep both clipping endpoints independently, then refine the endpoints in
// the neighborhood of the best affine grid. Include one-sided intervals.
void search_affine(Search& search, double low, double high) {
    const auto target = search.best.target;
    auto bounds = [&](double left, double right) {
        if (left < right) search.consider(make_asymmetric_scale(left, right, target));
    };
    constexpr int steps = 16;
    for (int i = 0; i <= (low < 0 ? steps : 0); ++i) {
        for (int j = 0; j <= (high > 0 ? steps : 0); ++j) {
            bounds(low * i / steps, high * j / steps);
        }
    }
    const double limit = positive_limit(target);
    double step = (high - low) / steps;
    for (int i = 0; i < 14 && search.loss > 0; ++i) {
        const auto p = search.best;
        const double left = ((target == fp8 ? -limit : 0) - p.zero_point) * p.scale;
        const double right = ((target == fp8 ? limit : 2 * limit + 1) - p.zero_point) * p.scale;
        step *= 0.5;
        bounds(left - step, right);
        bounds(std::min(0.0, left + step), right);
        bounds(left, right + step);
        bounds(left, std::max(0.0, right - step));
    }
}

struct Score {
    double loss{};
    double cross{};
    double energy{};
};

Score score(std::span<const float> values, QuantizationParams params) {
    Score result;
    const Quantizer q(params);
    for (double v : values) {
        const double code = q.units(v);
        const double error = v - params.scale * code;
        result.loss += error * error;
        result.cross += code * v;
        result.energy += code * code;
    }
    return result;
}

QuantizationParams solve(std::span<const float> values, QuantTarget target, bool asymmetric) {
    if (values.empty()) throw std::invalid_argument("empty calibration sample");
    AbsMaxObserver observer;
    observer.update(values);
    const auto stats = observer.stats().front();
    const double low = std::min(0.0f, stats.min);
    const double high = std::max(0.0f, stats.max);
    const auto baseline = asymmetric ? make_asymmetric_scale(low, high, target)
                                     : make_symmetric_scale(stats.absmax, target);
    if (low == high) return baseline;

    const auto points = distribution(values, stats.absmax);
    Search search{points, baseline};
    auto upper = baseline;
    // With shifted FP8, a wider range can put a dense cluster near code
    // zero, where E4M3 has its finest resolution. The grid still includes
    // the full-range baseline at its midpoint.
    if (asymmetric && target == fp8) upper.scale *= 2;
    search_scale(search, upper);
    auto centered = make_symmetric_scale(stats.absmax, target);
    if (asymmetric) {
        // A centered affine grid can also use the symmetric solution.
        centered.asymmetric = true;
        if (target != fp8) centered.zero_point = positive_limit(target) + (-low > high ? 1 : 0);
        search_scale(search, centered);
        search_affine(search, low, high);
    }

    // Validate on raw samples, including the full-range alternative. With codes
    // fixed, the least-squares scale is dot(x, code) / dot(code, code).
    auto selected = search.best;
    auto best = score(values, selected);
    auto compare = [&](QuantizationParams alternative) {
        const auto other = score(values, alternative);
        if (other.loss < best.loss) {
            best = other;
            selected = alternative;
        }
    };
    if (points.size() < values.size()) {
        compare(baseline);
        if (asymmetric) compare(centered);
    }
    if (best.energy > 0 && best.cross > 0 && best.loss > 0) {
        auto refined = selected;
        refined.scale = best.cross / best.energy;
        compare(refined);
    }
    return selected;
}

} // namespace

double QuantizationParams::reconstruct(double value) const {
    if (!std::isfinite(value) || !std::isfinite(scale) || scale <= 0 || !std::isfinite(zero_point)) {
        throw std::invalid_argument("invalid quantizer or sample");
    }
    return scale * Quantizer(*this).units(value);
}

QuantizationParams make_symmetric_scale(double absmax, QuantTarget target) {
    if (!std::isfinite(absmax) || absmax < 0) throw std::invalid_argument("invalid absolute maximum");
    const auto limit = positive_limit(target);
    return {target, step_size(0, absmax, limit), 0, false};
}

QuantizationParams make_asymmetric_scale(double min, double max, QuantTarget target) {
    if (!std::isfinite(min) || !std::isfinite(max) || min > max) {
        throw std::invalid_argument("invalid calibration range");
    }
    min = std::min(min, 0.0);
    max = std::max(max, 0.0);
    const double limit = positive_limit(target);
    if (min == max) return {target, 1, 0, true};
    if (target == fp8) {
        const double scale = step_size(min, max, 2 * limit);
        return {target, scale, round_fp8(-limit - min / scale), true};
    }
    const double levels = 2 * limit + 1;
    const double scale = step_size(min, max, levels);
    return {target, scale, std::clamp(std::round(-min / scale), 0.0, levels), true};
}

QuantizationParams solve_mse_scale_symmetric(std::span<const float> values, QuantTarget target) {
    return solve(values, target, false);
}

QuantizationParams solve_mse_scale_asymmetric(std::span<const float> values, QuantTarget target) {
    return solve(values, target, true);
}

QuantizationParams solve_mse_scale_symmetric(const HistogramObserver& histogram, QuantTarget target) {
    if (!histogram.count()) throw std::invalid_argument("empty calibration histogram");
    const auto full = make_symmetric_scale(histogram.absmax(), target);
    if (histogram.absmax() == 0) return full;
    std::vector<Point> points;
    for (std::size_t i = 0; i < histogram.bin_count; ++i) {
        if (!histogram.bins()[i]) continue;
        const double center = (static_cast<double>(i) + 0.5) * histogram.bin_width();
        points.push_back({std::min(center, static_cast<double>(histogram.absmax())),
                          static_cast<double>(histogram.bins()[i])});
    }
    Search search{points, full};
    search_scale(search, full);
    return search.best;
}

void compute_smoothquant_scales(std::span<const float> act_absmax,
                                std::span<const float> weight_absmax,
                                double alpha, double clamp_min,
                                std::span<float> out_scales) {
    if (act_absmax.size() != weight_absmax.size() || act_absmax.size() != out_scales.size() ||
        !(alpha >= 0 && alpha <= 1) || !std::isfinite(clamp_min) || clamp_min <= 0) {
        throw std::invalid_argument("invalid SmoothQuant shape or parameters");
    }
    for (std::size_t i = 0; i < act_absmax.size(); ++i) {
        const double a = act_absmax[i];
        const double w = weight_absmax[i];
        if (!std::isfinite(a) || !std::isfinite(w) || a < 0 || w < 0) {
            throw std::invalid_argument("invalid channel magnitude");
        }
        const double scale = std::pow(std::max(a, clamp_min), alpha)
                           / std::pow(std::max(w, clamp_min), 1 - alpha);
        out_scales[i] = static_cast<float>(std::clamp(scale,
            static_cast<double>(std::numeric_limits<float>::denorm_min()),
            static_cast<double>(std::numeric_limits<float>::max())));
    }
}

QuantError compute_quant_error(std::span<const float> orig, std::span<const float> recon) {
    if (orig.empty() || orig.size() != recon.size()) throw std::invalid_argument("invalid error spans");
    double squared_error = 0;
    double worst = 0;
    double signal = 0;
    double restored = 0;
    double dot = 0;
    for (std::size_t i = 0; i < orig.size(); ++i) {
        const double a = orig[i];
        const double b = recon[i];
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::invalid_argument("nonfinite sample");
        const double error = a - b;
        squared_error += error * error;
        worst = std::max(worst, std::abs(error));
        signal += a * a;
        restored += b * b;
        dot += a * b;
    }
    const double mse = squared_error / static_cast<double>(orig.size());
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const double sqnr = squared_error == 0 ? infinity
                      : signal == 0 ? -infinity : 10 * std::log10(signal / squared_error);
    const double cosine = signal == 0 || restored == 0 ? (signal == restored ? 1.0 : 0.0)
                         : std::clamp(dot / std::sqrt(signal * restored), -1.0, 1.0);
    return {mse, std::sqrt(mse), worst, sqnr, cosine};
}

} // namespace qcs
