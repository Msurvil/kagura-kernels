#include "waterfall/export.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace waterfall {
namespace {

void number(std::string& output, double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("cannot export non-finite value");
    }
    char buffer[320]; // Sign, up to 309 integral digits, decimal point and three decimals.
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, value,
                                             std::chars_format::fixed, 3);
    if (error != std::errc{}) {
        throw std::overflow_error("cannot format number");
    }
    const std::string_view formatted(buffer, static_cast<std::size_t>(end - buffer));
    output.append(formatted == "-0.000" ? formatted.substr(1) : formatted);
}

void csv_label(std::string& output, std::string_view label) {
    if (label.find_first_of(",\"\r\n") == std::string_view::npos) {
        output.append(label);
        return;
    }
    output += '"';
    for (char ch : label) {
        if (ch == '"') {
            output += '"';
        }
        output += ch;
    }
    output += '"';
}

void markdown_label(std::string& output, std::string_view label) {
    for (std::size_t i = 0; i < label.size(); ++i) {
        switch (label[i]) {
        case '\r':
            if (i + 1 < label.size() && label[i + 1] == '\n') {
                ++i;
            }
            [[fallthrough]];
        case '\n': output += "<br>"; break;
        case '&': output += "&amp;"; break;
        case '<': output += "&lt;"; break;
        case '>': output += "&gt;"; break;
        case '|': case '\\': case '*': case '_': case '`':
            output += '\\';
            [[fallthrough]];
        default: output += label[i]; break;
        }
    }
}

std::string render(std::span<const Row> rows, bool markdown) {
    std::string out = markdown
        ? "| Wave | ms/round | Saved ms | tok/s | Gain tok/s | % SOL | SOL change (pp) | Bottleneck |\n"
          "|:---|---:|---:|---:|---:|---:|---:|:---|\n"
        : "wave,ms_per_round,saved_ms,tok_s,gained_tok_s,sol_percent,delta_sol_points,bottleneck\n";
    const auto separator = markdown ? " | " : ",";
    for (const auto& row : rows) {
        if (markdown) {
            out += "| ";
            markdown_label(out, row.name);
        } else {
            csv_label(out, row.name);
        }
        for (double value : {row.metrics.round_ms, row.saved_ms, row.metrics.tok_s,
                             row.gained_tok_s, row.metrics.sol_percent, row.delta_sol_points}) {
            out += separator;
            number(out, value);
        }
        out += separator;
        out += lane_name(row.metrics.bottleneck);
        out += markdown ? " |\n" : "\n";
    }
    return out;
}

} // namespace

std::string to_csv(std::span<const Row> rows) {
    return render(rows, false);
}

std::string to_markdown(std::span<const Row> rows) {
    return render(rows, true);
}

} // namespace waterfall
