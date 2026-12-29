#include "ggdiff/report.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>

namespace ggdiff {
namespace {

const char* label(Format format) {
    return format == Format::GGUF ? "GGUF" : "Safetensors";
}

void quoted_name(std::ostream& out, std::string_view s, bool json) {
    constexpr char hex[] = "0123456789abcdef";
    if (json) out.put('"');
    for (unsigned char c : s) {
        if (c < 32 || c == 127) {
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else if (json) {
            if (c == '"' || c == '\\') out.put('\\');
            out.put(static_cast<char>(c));
        } else if (std::string_view("|&<>*_`[]~\\").find(static_cast<char>(c)) != std::string_view::npos) {
            out << "&#" << unsigned{c} << ';';
        } else {
            out.put(static_cast<char>(c));
        }
    }
    if (json) out.put('"');
}

void shape(std::ostream& out, const std::optional<Tensor>& t, bool json) {
    if (!t) {
        out << (json ? "null" : "-");
        return;
    }
    if (json) out << "{\"dtype\":\"" << t->dtype << "\",\"shape\":";
    else out << t->dtype << ' ';
    out << '[';
    for (std::size_t i = 0; i < t->shape.size(); ++i) {
        if (i) out << ',';
        out << t->shape[i];
    }
    out << ']';
    if (json) out << '}';
}

void number(std::ostream& out, double value, bool json) {
    if (std::isnan(value)) out << (json ? "null" : "invalid");
    else if (std::isinf(value)) {
        if (json) out << '"';
        out << (value < 0 ? "-inf" : "+inf");
        if (json) out << '"';
    } else out << value;
}

void json_metrics(std::ostream& out, const std::optional<Metrics>& m) {
    if (!m) {
        out << "null";
        return;
    }
    out << "{\"samples\":" << m->samples << ",\"bytes_read\":" << m->bytes_read
        << ",\"non_finite\":" << m->non_finite << ",\"rmse\":";
    number(out, m->rmse, true);
    out << ",\"max_abs_err\":";
    number(out, m->max_abs_err, true);
    out << ",\"cosine\":";
    number(out, m->cosine, true);
    out << ",\"sqnr_db\":";
    number(out, m->sqnr_db, true);
    out << '}';
}

void md_row(std::ostream& out, const Difference& d) {
    out << "| ";
    quoted_name(out, d.name(), false);
    out << " | " << status_name(d.status) << " | ";
    shape(out, d.a, false);
    out << " | ";
    shape(out, d.b, false);
    if (const auto& m = d.metrics) {
        out << " | " << m->samples << '/' << d.a->elements;
        for (auto x : {m->rmse, m->max_abs_err, m->cosine, m->sqnr_db}) {
            out << " | ";
            number(out, x, false);
        }
    } else {
        out << " | - | - | - | - | -";
    }
    out << " | " << (d.failure.empty() ? "-" : d.failure) << " |\n";
}

constexpr auto columns =
    "| Tensor | Status | Model A | Model B | Samples | RMSE | Max abs err | Cosine | SQNR (dB) | Failed |\n"
    "|:---|:---|:---|:---|---:|---:|---:|---:|---:|:---|\n";

} // namespace

void write_json(std::ostream& dest, const Report& r) {
    std::ostream out(dest.rdbuf());
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\n  \"model_a\":\"" << label(r.format_a) << "\",\"model_b\":\"" << label(r.format_b)
        << "\",\"passed\":" << r.passed() << ",\"failures\":" << r.failures
        << ",\n  \"max_samples\":" << r.options.sampling.max_samples
        << ",\"seed\":" << r.options.sampling.seed;
    const auto& t = r.options.thresholds;
    out << ",\"thresholds\":{\"strict_topology\":" << t.strict_topology;
    if (t.max_rmse) out << ",\"max_rmse\":" << *t.max_rmse;
    if (t.max_abs_err) out << ",\"max_abs_err\":" << *t.max_abs_err;
    if (t.min_cosine) out << ",\"min_cosine\":" << *t.min_cosine;
    if (t.min_sqnr_db) out << ",\"min_sqnr_db\":" << *t.min_sqnr_db;
    out << "},\n  \"counts\":{";
    for (std::size_t i = 0; i < r.counts.size(); ++i) {
        if (i) out << ',';
        out << '"' << status_name(static_cast<Status>(i)) << "\":" << r.counts[i];
    }
    out << "},\n  \"top_10\":[";
    for (std::size_t i = 0; i < r.top.size(); ++i) {
        if (i) out << ',';
        const auto& d = r.tensors[r.top[i]];
        out << "{\"name\":";
        quoted_name(out, d.name(), true);
        out << ",\"metrics\":";
        json_metrics(out, d.metrics);
        out << '}';
    }
    out << "],\n  \"tensors\":[";
    bool first = true;
    for (const auto& d : r.tensors) {
        if (!first) out << ',';
        first = false;
        out << "\n    {\"name\":";
        quoted_name(out, d.name(), true);
        out << ",\"status\":\"" << status_name(d.status) << "\",\"a\":";
        shape(out, d.a, true);
        out << ",\"b\":";
        shape(out, d.b, true);
        out << ",\"metrics\":";
        json_metrics(out, d.metrics);
        out << ",\"failure\":";
        quoted_name(out, d.failure, true);
        out << '}';
    }
    out << "\n  ]\n}\n";
    if (!out) dest.setstate(std::ios::badbit);
}

void write_markdown(std::ostream& dest, const Report& r) {
    std::ostream out(dest.rdbuf());
    out.imbue(std::locale::classic());
    out << std::setprecision(8)
        << "# Tensor diff\n\n**" << (r.passed() ? "PASS" : "FAIL") << "** (" << r.failures
        << " failed)  \nModel A (" << label(r.format_a) << ") vs Model B (" << label(r.format_b)
        << ")  \nSample limit ";
    if (r.options.sampling.max_samples == std::numeric_limits<std::uint64_t>::max()) out << "all";
    else out << r.options.sampling.max_samples;
    out << ", seed " << r.options.sampling.seed;
    const auto& t = r.options.thresholds;
    if (t.strict_topology) out << ", strict topology";
    if (t.max_rmse) out << ", RMSE <= " << *t.max_rmse;
    if (t.max_abs_err) out << ", max abs err <= " << *t.max_abs_err;
    if (t.min_cosine) out << ", cosine >= " << *t.min_cosine;
    if (t.min_sqnr_db) out << ", SQNR >= " << *t.min_sqnr_db << " dB";
    out << "\n\n";
    for (std::size_t i = 0; i < r.counts.size(); ++i) {
        if (i) out << " | ";
        out << status_name(static_cast<Status>(i)) << ' ' << r.counts[i];
    }
    out << "\n\n## Top 10 by RMSE\n\n";
    if (r.top.empty()) out << "No sampled drift.\n";
    else {
        out << columns;
        for (auto i : r.top) md_row(out, r.tensors[i]);
    }
    out << "\n## All tensors\n\n" << columns;
    for (const auto& d : r.tensors) md_row(out, d);
    if (!out) dest.setstate(std::ios::badbit);
}

} // namespace ggdiff
