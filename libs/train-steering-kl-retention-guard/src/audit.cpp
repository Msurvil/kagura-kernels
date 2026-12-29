#include <retention_guard/audit.hpp>
#include "detail.hpp"

#include <charconv>
#include <string_view>

namespace retention_guard {
namespace {

std::string number(double value) {
    if (!std::isfinite(value)) return "null";
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::general);
    return {buffer, result.ptr};
}

std::string quote(std::string_view name) {
    constexpr char hex[] = "0123456789abcdef";
    std::string s = "\"";
    for (const unsigned char c : name) {
        if (c < 32) {
            s += "\\u00";
            s += hex[c / 16];
            s += hex[c % 16];
        } else {
            if (c == '"' || c == '\\') s += '\\';
            s += static_cast<char>(c);
        }
    }
    return s + '"';
}

std::string cell(std::string_view name) {
    std::string s;
    for (const unsigned char c : name) {
        if (c < 32) s += " ";
        else if (c == '<') s += "&lt;";
        else if (c == '>') s += "&gt;";
        else if (c == '&') s += "&amp;";
        else {
            if (std::string_view("|\\*_~[]`").find(char(c)) != std::string_view::npos) s += '\\';
            s += char(c);
        }
    }
    return s;
}

struct Margins {
    double kl;
    double top1;
    bool passed() const { return kl >= 0 && top1 >= 0; }
};

Margins margins(const Metrics& m, Bounds b) {
    return {b.kl_cap - m.kl, m.top1_preserve - b.top1_floor};
}

std::string metric_json(const Metrics& m, Bounds b) {
    const auto room = margins(m, b);
    return "{\"kl\":" + number(m.kl) + ",\"jsd\":" + number(m.jsd) +
           ",\"top1_preserve\":" + number(m.top1_preserve) +
           ",\"top1_flip_rate\":" + number(m.top1_flip_rate()) +
           ",\"top5_overlap\":" + number(m.top5_overlap) +
           ",\"top5_flip_rate\":" + number(m.top5_flip_rate()) +
           ",\"perplexity_ratio\":" + number(m.perplexity_ratio) +
           ",\"target_shift\":" + number(m.target_shift) +
           ",\"kl_margin\":" + number(room.kl) + ",\"top1_margin\":" + number(room.top1) +
           ",\"retention_ok\":" + (room.passed() ? "true" : "false") + "}";
}

std::string margin_cell(double margin) {
    const auto text = number(margin);
    return margin < 0 ? "**" + text + "**" : text;
}

std::string metric_row(const std::string& name, const Metrics& m, Bounds b) {
    const auto room = margins(m, b);
    return "| " + name + " | " + number(m.kl) + " | " + margin_cell(room.kl) + " | " +
           number(m.jsd) + " | " + number(m.top1_preserve) + " | " + margin_cell(room.top1) +
           " | " + number(m.top1_flip_rate()) + " | " + number(m.top5_overlap) + " | " +
           number(m.top5_flip_rate()) + " | " +
           (std::isfinite(m.perplexity_ratio) ? number(m.perplexity_ratio) : "overflow") +
           " | " + number(m.target_shift) + " | " + (room.passed() ? "PASS" : "**FAIL**") + " |\n";
}

std::string status_name(SearchStatus status) {
    switch (status) {
        case SearchStatus::accepted: return "accepted";
        case SearchStatus::infeasible: return "infeasible";
        case SearchStatus::iteration_limit: return "iteration_limit";
    }
    throw std::invalid_argument("invalid search status");
}

}  // namespace

std::string audit_json(std::span<const Evaluation> evaluations, Bounds bounds) {
    detail::validate_bounds(bounds);
    std::string s = "{\"bounds\":{\"kl_cap\":" + number(bounds.kl_cap) +
                    ",\"top1_floor\":" + number(bounds.top1_floor) +
                    ",\"min_target_shift\":" + number(bounds.min_target_shift) +
                    "},\"evaluations\":[";
    for (const auto& e : evaluations) {
        if (s.back() != '[') s += ',';
        const auto decision = check(e.summary, bounds);
        s += "{\"alpha\":" + number(e.alpha) + ",\"decision\":" +
             (decision.accepted() ? "\"accept\"" : "\"rollback\"") +
             ",\"target_shift\":" + number(e.summary.target_shift) +
             ",\"target_margin\":" + number(e.summary.target_shift - bounds.min_target_shift) +
             ",\"worst\":" + metric_json(e.summary.worst, bounds) + ",\"domains\":[";
        for (const auto& d : e.domains) {
            if (s.back() != '[') s += ',';
            s += "{\"name\":" + quote(d.name) + ",\"samples\":" + std::to_string(d.samples) +
                 ",\"metrics\":" + metric_json(d.metrics, bounds) + "}";
        }
        s += "]}";
    }
    return s + "]}";
}

std::string audit_markdown(std::span<const Evaluation> evaluations, Bounds bounds) {
    detail::validate_bounds(bounds);
    std::string s = "# Retention audit\n\nKL cap " + number(bounds.kl_cap) +
                    ", Top-1 floor " + number(bounds.top1_floor) + ", minimum target shift " +
                    number(bounds.min_target_shift) + ". Negative margins indicate violations.\n";
    for (const auto& e : evaluations) {
        s += "\n## Scale " + number(e.alpha) +
             (check(e.summary, bounds).accepted() ? " (ACCEPT)" : " (ROLLBACK)") +
             "\n\nPooled target shift " + number(e.summary.target_shift) +
             ", margin " + margin_cell(e.summary.target_shift - bounds.min_target_shift) + ".\n\n"
             "| Domain | KL | KL margin | JSD | Top-1 | Top-1 margin | Top-1 flip | Top-5 overlap "
             "| Top-5 flip | PPL ratio | Target shift | Retention |\n"
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n";
        for (const auto& d : e.domains) s += metric_row(cell(d.name), d.metrics, bounds);
        s += metric_row("**Worst per metric**", e.summary.worst, bounds);
    }
    return s;
}

std::string audit_json(const SearchResult& result) {
    return "{\"status\":\"" + status_name(result.status) + "\",\"applied_alpha\":" +
           number(result.applied_alpha) + ",\"upper_bound\":" + number(result.upper_bound) +
           ",\"iterations\":" + std::to_string(result.iterations) + ",\"candidate_audit\":" +
           audit_json(std::span(&result.candidate, 1), result.bounds) + "}";
}

std::string audit_markdown(const SearchResult& result) {
    return "# Scale search\n\n**" + std::string(result.accepted() ? "ACCEPT" : "ROLLBACK") +
           "** (" + status_name(result.status) + "). Applied scale " + number(result.applied_alpha) +
           ", upper bound " + number(result.upper_bound) + ", bisections " +
           std::to_string(result.iterations) +
           ". The table evaluates the candidate independently of convergence.\n\n" +
           audit_markdown(std::span(&result.candidate, 1), result.bounds);
}

}  // namespace retention_guard
