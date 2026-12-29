// SPDX-License-Identifier: MIT
#include "telemetry/diff.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace telemetry {

bool StageDiff::regressed() const noexcept {
    return std::any_of(changes.begin(), changes.end(), [](const Change& c) { return c.regressed; });
}

std::string_view StageDiff::status() const noexcept {
    if (!before_count) {
        return after_count ? "added" : "empty";
    }
    if (!after_count) {
        return "removed";
    }
    return regressed() ? "regression" : "pass";
}

bool Diff::regressed() const noexcept {
    return std::any_of(stages.begin(), stages.end(), [](const StageDiff& s) { return s.regressed(); });
}

Diff compare(const Snapshot& before, const Snapshot& after, double threshold_pct) {
    if (!std::isfinite(threshold_pct) || threshold_pct < 0) {
        throw std::invalid_argument("threshold must be a finite nonnegative percentage");
    }
    Diff diff{threshold_pct, before.dropped, after.dropped, {}};
    auto a = before.stages.begin();
    auto b = after.stages.begin();
    // Walk the sorted union, including stages seen in just one run.
    while (a != before.stages.end() || b != after.stages.end()) {
        auto& row = diff.stages.emplace_back();
        row.id = b == after.stages.end() ||
                 (a != before.stages.end() && a->first < b->first) ? a->first : b->first;
        Quantiles old_values{}, new_values{};
        if (a != before.stages.end() && a->first == row.id) {
            row.before_count = a->second.count();
            old_values = a++->second.quantiles();
        }
        if (b != after.stages.end() && b->first == row.id) {
            row.after_count = b->second.count();
            new_values = b++->second.quantiles();
        }
        for (std::size_t i = 0; i < row.changes.size(); ++i) {
            auto& c = row.changes[i];
            c.before_ns = old_values[i];
            c.after_ns = new_values[i];
            if (row.before_count && row.after_count) {
                const double base = static_cast<double>(c.before_ns);
                c.delta_pct = (static_cast<double>(c.after_ns) - base) * 100.0 / base;
                c.regressed = *c.delta_pct > threshold_pct;
            }
        }
    }
    return diff;
}

std::string to_markdown(const Diff& diff) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "# Telemetry comparison\n\n**" << (diff.regressed() ? "REGRESSION" : "PASS")
        << "** at a " << diff.threshold_pct << "% threshold. "
        << "Values show before → after in ns. Bold changes exceed the threshold.\n\n"
        << "Dropped events " << diff.before_dropped << " → " << diff.after_dropped << "\n\n"
        << "| Stage | Samples | P50 | P90 | P95 | P99 | P99.9 | Result |\n"
        << "|:--|--:|--:|--:|--:|--:|--:|:--|\n" << std::fixed << std::setprecision(2);
    for (const auto& row : diff.stages) {
        out << "| " << stage_name(row.id) << " | " << row.before_count << " → " << row.after_count;
        for (const auto& c : row.changes) {
            out << " | " << (c.regressed ? "**" : "")
                << (row.before_count ? std::to_string(c.before_ns) : "—") << " → "
                << (row.after_count ? std::to_string(c.after_ns) : "—");
            if (c.delta_pct) {
                out << " (" << std::showpos << *c.delta_pct << std::noshowpos << "%)";
            }
            if (c.regressed) {
                out << "**";
            }
        }
        out << " | " << row.status() << " |\n";
    }
    return out.str();
}

std::string to_json(const Diff& diff) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\"schema\":\"telemetry-diff/v1\",\"threshold_pct\":" << diff.threshold_pct
        << ",\"regressed\":" << diff.regressed()
        << ",\"before_dropped\":" << diff.before_dropped
        << ",\"after_dropped\":" << diff.after_dropped << ",\"stages\":[";
    bool first = true;
    for (const auto& row : diff.stages) {
        out << (first ? "\n  {" : ",\n  {") << "\"id\":" << row.id << ",\"name\":\""
            << stage_name(row.id) << "\",\"before_count\":" << row.before_count
            << ",\"after_count\":" << row.after_count << ",\"status\":\"" << row.status()
            << "\",\"regressed\":" << row.regressed() << ",\"quantiles\":{";
        first = false;
        for (std::size_t i = 0; i < row.changes.size(); ++i) {
            const auto& c = row.changes[i];
            out << (i ? ",\"" : "\"") << quantile_keys[i] << "\":{\"before_ns\":"
                << (row.before_count ? std::to_string(c.before_ns) : "null")
                << ",\"after_ns\":" << (row.after_count ? std::to_string(c.after_ns) : "null")
                << ",\"delta_pct\":";
            if (c.delta_pct) {
                out << *c.delta_pct;
            } else {
                out << "null";
            }
            out << ",\"regressed\":" << c.regressed << '}';
        }
        out << "}}";
    }
    out << "\n]}\n";
    return out.str();
}

} // namespace telemetry
