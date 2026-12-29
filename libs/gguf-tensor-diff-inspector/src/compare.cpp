#include "ggdiff/compare.hpp"
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ggdiff {
namespace {

using detail::u64;
constexpr unsigned window = 256;

struct Random {
    u64 state;

    Random(u64 seed, std::string_view name) : state(seed ^ 14695981039346656037ull) {
        for (unsigned char c : name) state = (state ^ c) * 1099511628211ull;
    }

    u64 next() noexcept {
        u64 x = (state += 0x9e3779b97f4a7c15ull);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }
};

class Slice {
    Archive& archive;
    const Tensor& tensor;
    const detail::Layout& fmt;
    std::array<std::uint8_t, window * 8> data;
    unsigned prefix = 0;

public:
    Slice(Archive& file, const Tensor& t)
        : archive(file), tensor(t), fmt(detail::layout(t.dtype)) {
        if (t.elements % fmt.block || detail::product(t.elements / fmt.block, fmt.bytes) != t.bytes)
            detail::invalid("invalid tensor extent");
    }

    unsigned load(u64 start, unsigned width) {
        prefix = static_cast<unsigned>(start % fmt.block);
        const auto blocks = (prefix + width + fmt.block - 1) / fmt.block;
        const auto bytes = blocks * fmt.bytes;
        const u64 pos = start / fmt.block * fmt.bytes;
        if (bytes > data.size() || tensor.offset > std::numeric_limits<u64>::max() - pos)
            detail::invalid("invalid slice range");
        archive.read_at(tensor.offset + pos, {data.data(), bytes});
        return bytes;
    }

    float operator[](unsigned j) const noexcept {
        j += prefix;
        return detail::decode(fmt.code, data.data() + j / fmt.block * fmt.bytes, j % fmt.block);
    }
};

struct Sum {
    double value = 0;
    double correction = 0;

    void add(double x) noexcept {
        const double increment = x - correction;
        const double updated = value + increment;
        correction = (updated - value) - increment;
        value = updated;
    }
};

struct Accumulator {
    Metrics result;
    Sum aa, bb, ab, error;

    void add(double x, double y) noexcept {
        ++result.samples;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++result.non_finite;
            return;
        }
        const double delta = x - y;
        result.max_abs_err = std::max(result.max_abs_err, std::abs(delta));
        aa.add(x * x);
        bb.add(y * y);
        ab.add(x * y);
        error.add(delta * delta);
    }

    Metrics finish() noexcept {
        constexpr double inf = std::numeric_limits<double>::infinity();
        if (result.non_finite) {
            result.rmse = result.max_abs_err = result.cosine = result.sqnr_db =
                std::numeric_limits<double>::quiet_NaN();
        } else if (error.value == 0) {
            result.sqnr_db = inf;
        } else {
            result.rmse = std::sqrt(error.value / static_cast<double>(result.samples));
            result.cosine = aa.value && bb.value
                ? std::clamp(ab.value / std::sqrt(aa.value * bb.value), -1., 1.) : 0.;
            result.sqnr_db = aa.value ? 10. * std::log10(aa.value / error.value) : -inf;
        }
        return result;
    }
};

void validate(const Options& opts) {
    if (opts.sampling.max_samples == 0) detail::invalid("sample budget must be positive");
    const auto& t = opts.thresholds;
    for (auto v : {t.max_rmse, t.max_abs_err, t.min_cosine, t.min_sqnr_db})
        if (v && !std::isfinite(*v)) detail::invalid("thresholds must be finite");
    if ((t.max_rmse && *t.max_rmse < 0) || (t.max_abs_err && *t.max_abs_err < 0) ||
        (t.min_cosine && std::abs(*t.min_cosine) > 1))
        detail::invalid("threshold out of range");
}

void evaluate(Difference& d, const Thresholds& t) {
    auto fail = [&](const char* reason) {
        if (!d.failure.empty()) d.failure += ", ";
        d.failure += reason;
    };
    if (t.strict_topology && d.status != Status::Matched) fail("topology");
    if (!d.metrics) {
        if (t.max_rmse || t.max_abs_err || t.min_cosine || t.min_sqnr_db) fail("no comparison");
        return;
    }
    const auto& m = *d.metrics;
    if (m.non_finite) fail("non-finite");
    if (t.max_rmse && m.rmse > *t.max_rmse) fail("rmse");
    if (t.max_abs_err && m.max_abs_err > *t.max_abs_err) fail("max_abs_err");
    if (t.min_cosine && m.cosine < *t.min_cosine) fail("cosine");
    if (t.min_sqnr_db && m.sqnr_db < *t.min_sqnr_db) fail("sqnr_db");
}

void rank(Report& report) {
    auto worse = [&](std::size_t i, std::size_t j) {
        const auto& x = *report.tensors[i].metrics;
        const auto& y = *report.tensors[j].metrics;
        if (x.non_finite != y.non_finite) return x.non_finite > y.non_finite;
        if (!x.non_finite) {
            if (x.rmse != y.rmse) return x.rmse > y.rmse;
            if (x.max_abs_err != y.max_abs_err) return x.max_abs_err > y.max_abs_err;
        }
        return i < j;
    };
    for (std::size_t i = 0; i < report.tensors.size(); ++i) {
        const auto& m = report.tensors[i].metrics;
        if (!m || (!m->non_finite && m->max_abs_err == 0)) continue;
        auto& top = report.top;
        auto pos = std::lower_bound(top.begin(), top.end(), i, worse);
        if (pos != top.end() || top.size() < 10) top.insert(pos, i);
        if (top.size() > 10) top.pop_back();
    }
}

} // namespace

Metrics compare_tensor(Archive& a, const Tensor& ta, Archive& b, const Tensor& tb,
                       Sampling sampling) {
    if (ta.shape != tb.shape || ta.elements != tb.elements) detail::invalid("shapes differ");
    if (!sampling.max_samples) detail::invalid("sample budget must be positive");
    Slice x(a, ta), y(b, tb);
    Accumulator acc;
    const u64 n = ta.elements;
    const u64 want = std::min(n, sampling.max_samples);
    if (want == n) {
        // The window is a multiple of every supported encoding block.
        for (u64 start = 0; start < n;) {
            const auto count = static_cast<unsigned>(std::min<u64>(window, n - start));
            acc.result.bytes_read += x.load(start, count);
            acc.result.bytes_read += y.load(start, count);
            for (unsigned j = 0; j < count; ++j) acc.add(x[j], y[j]);
            start += count;
        }
        return acc.finish();
    }
    Random rng(sampling.seed, ta.name);
    const u64 strata = 1 + (want - 1) / (window / 2);
    u64 base = 0;
    for (u64 s = 0; s < strata; ++s) {
        // Divide both the tensor and the budget without multiplying large offsets.
        const u64 length = n / strata + (s < n % strata);
        const auto count = static_cast<unsigned>(want / strata + (s < want % strata));
        const auto width = static_cast<unsigned>(std::min<u64>(length, 2 * count));
        const u64 start = base + rng.next() % (length - width + 1);
        acc.result.bytes_read += x.load(start, width);
        acc.result.bytes_read += y.load(start, width);
        unsigned index = static_cast<unsigned>(rng.next() % width);
        unsigned step = static_cast<unsigned>(rng.next() % width);
        // A coprime stride visits every slot once before it wraps.
        while (std::gcd(step, width) != 1) ++step;
        for (unsigned j = 0; j < count; ++j) {
            acc.add(x[index], y[index]);
            index += step;
            if (index >= width) index -= width;
        }
        base += length;
    }
    return acc.finish();
}

std::string_view status_name(Status status) noexcept {
    switch (status) {
    case Status::Matched: return "Matched";
    case Status::OnlyInA: return "OnlyInA";
    case Status::OnlyInB: return "OnlyInB";
    case Status::ShapeMismatch: return "ShapeMismatch";
    case Status::DtypeChanged: return "DtypeChanged";
    }
    return "Invalid";
}

Report compare(Archive& a, Archive& b, Options options) {
    validate(options);
    Report report{a.format(), b.format(), options, {}, {}, {}, 0};
    const auto left = a.tensors();
    const auto right = b.tensors();
    report.tensors.reserve(std::max(left.size(), right.size()));
    std::size_t i = 0, j = 0;
    while (i < left.size() || j < right.size()) {
        auto& d = report.tensors.emplace_back();
        if (j == right.size() || (i < left.size() && left[i].name < right[j].name)) {
            d.a = left[i++];
            d.status = Status::OnlyInA;
        } else if (i == left.size() || right[j].name < left[i].name) {
            d.b = right[j++];
            d.status = Status::OnlyInB;
        } else {
            d.a = left[i++];
            d.b = right[j++];
            if (d.a->shape != d.b->shape) {
                d.status = Status::ShapeMismatch;
            } else {
                d.status = d.a->dtype == d.b->dtype ? Status::Matched : Status::DtypeChanged;
                d.metrics = compare_tensor(a, *d.a, b, *d.b, options.sampling);
            }
        }
        ++report.counts[static_cast<std::size_t>(d.status)];
        evaluate(d, options.thresholds);
        if (!d.failure.empty()) ++report.failures;
    }
    rank(report);
    return report;
}

} // namespace ggdiff
