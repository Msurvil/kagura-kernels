#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace bench_stat {
namespace detail {

void validate_report(const Report& report) {
    std::set<std::string_view> seen;
    for (const auto& entry : report) {
        if (entry.name.empty() || !seen.insert(entry.name).second) {
            throw std::invalid_argument("benchmark names must be nonempty and unique");
        }
        if (!entry.iterations_per_sample || entry.samples_ns.empty()) {
            throw std::invalid_argument("benchmark must contain iterations and samples");
        }
        for (double x : entry.samples_ns) {
            if (!std::isfinite(x) || x < 0) {
                throw std::invalid_argument("timings must be finite and nonnegative");
            }
        }
    }
}

std::string_view label(Verdict verdict) {
    switch (verdict) {
    case Verdict::pass: return "PASS";
    case Verdict::fail: return "FAIL";
    case Verdict::added: return "ADDED";
    case Verdict::removed: return "REMOVED";
    }
    throw std::invalid_argument("unknown verdict");
}

std::string_view label(FilterMode filter) {
    switch (filter) {
    case FilterMode::none: return "none";
    case FilterMode::percentile: return "percentile";
    case FilterMode::mad: return "mad";
    case FilterMode::percentile_and_mad: return "both";
    }
    throw std::invalid_argument("unknown filter");
}

} // namespace detail

bool Comparison::has_regressions() const {
    return std::any_of(rows.begin(), rows.end(), [](const ComparisonRow& row) {
        return row.verdict == Verdict::fail;
    });
}

Comparison compare_reports(const Report& baseline, const Report& candidate,
                           ComparisonOptions options) {
    detail::validate_report(baseline);
    detail::validate_report(candidate);
    if (!std::isfinite(options.threshold_percent) || options.threshold_percent < 0) {
        throw std::invalid_argument("threshold must be finite and nonnegative");
    }
    Comparison result{options, {}};
    std::map<std::string_view, const Benchmark*> remaining;
    for (const auto& entry : candidate) remaining.emplace(entry.name, &entry);

    for (const auto& before : baseline) {
        auto x = filter_samples(before.samples_ns, options.filter);
        ComparisonRow row{before.name, summarize(x, options.bootstrap), {}, {}, {}, Verdict::removed};
        if (const auto it = remaining.find(before.name); it != remaining.end()) {
            auto y = filter_samples(it->second->samples_ns, options.filter);
            row.candidate = summarize(y, options.bootstrap);
            row.test = mann_whitney_u(x, y);
            const double shift = row.test->shift;
            const double center = row.baseline->median;
            if (center > 0) {
                // Scale first when possible, keeping integral percentage boundaries exact.
                const double delta = std::abs(shift) <= std::numeric_limits<double>::max() / 100
                    ? (100 * shift) / center : (shift / center) * 100;
                if (std::isfinite(delta)) row.delta_percent = delta;
            }
            const bool slower = row.delta_percent ? *row.delta_percent > options.threshold_percent
                                                  : shift > 0;
            row.verdict = slower && row.test->p_value < 0.01 ? Verdict::fail : Verdict::pass;
            remaining.erase(it);
        }
        result.rows.push_back(std::move(row));
    }
    for (const auto& entry : candidate) {
        if (remaining.contains(entry.name)) {
            const auto y = filter_samples(entry.samples_ns, options.filter);
            result.rows.push_back({entry.name, {}, summarize(y, options.bootstrap), {}, {}, Verdict::added});
        }
    }
    return result;
}

namespace {

std::string markdown_name(std::string_view name) {
    std::string result;
    for (char c : name) {
        switch (c) {
        case '|': result += "&#124;"; break;
        case '<': result += "&lt;"; break;
        case '>': result += "&gt;"; break;
        case '&': result += "&amp;"; break;
        case '\n': result += "<br>"; break;
        case '\\': case '*': case '_': case '`': case '[': case ']':
            result += '\\';
            result += c;
            break;
        default: result += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
        }
    }
    return result;
}

std::ostream& operator<<(std::ostream& out, Interval ci) {
    return out << '[' << ci.low << ", " << ci.high << ']';
}

void show_median(std::ostream& out, const std::optional<SampleStats>& stats) {
    if (stats) out << stats->median << ' ' << stats->median_ci;
    else out << '-';
}

} // namespace

std::string to_markdown(const Report& report) {
    detail::validate_report(report);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "Timings in ns/iteration with 95% bootstrap intervals.\n\n"
        << "| Benchmark | n | Iterations/batch | Mean [CI] | SD | Median [CI] | p90 | p95 | p99 | MAD | CV % |\n"
        << "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        << std::setprecision(6);
    for (const auto& entry : report) {
        const auto s = summarize(entry.samples_ns);
        out << "| " << markdown_name(entry.name) << " | " << s.count << " | "
            << entry.iterations_per_sample << " | " << s.mean << ' ' << s.mean_ci
            << " | " << s.stddev << " | " << s.median << ' ' << s.median_ci
            << " | " << s.p90 << " | " << s.p95 << " | " << s.p99 << " | "
            << s.mad << " | " << s.cv_percent << " |\n";
    }
    return out.str();
}

std::string to_markdown(const Comparison& comparison) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "Medians in ns/iteration with 95% bootstrap intervals. Filter = "
        << detail::label(comparison.options.filter.mode) << ". "
        << "FAIL if p < 0.01 and shift > " << comparison.options.threshold_percent
        << "% of the baseline median.\n\n"
        << "| Benchmark | Before [CI] | After [CI] | HL shift (ns) | Delta | p (two-sided) | Result |\n"
        << "|:---|---:|---:|---:|---:|---:|:---|\n";
    for (const auto& row : comparison.rows) {
        out << std::defaultfloat << std::setprecision(6) << "| " << markdown_name(row.name) << " | ";
        show_median(out, row.baseline);
        out << " | ";
        show_median(out, row.candidate);
        if (row.test) {
            out << " | " << std::showpos << row.test->shift << " | ";
            if (row.delta_percent) out << std::fixed << std::setprecision(2) << *row.delta_percent << '%';
            else out << "n/a";
            out << " | " << std::noshowpos << std::defaultfloat << std::setprecision(5) << row.test->p_value;
        } else {
            out << " | - | - | -";
        }
        out << " | " << detail::label(row.verdict) << " |\n";
    }
    return out.str();
}

} // namespace bench_stat
