#include "rank_dp/export.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace rank_dp {
namespace {

void append_number(std::string& out, auto value) {
    char buffer[64];
    const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (ec != std::errc{}) {
        throw std::runtime_error("failed to format number");
    }
    out.append(buffer, end);
}

void append_name(std::string& out, std::string_view name, bool json) {
    constexpr char hex[] = "0123456789abcdef";
    out += '"';
    for (const char ch : name) {
        const auto byte = static_cast<unsigned char>(ch);
        if (json && byte < 0x20) {
            out += "\\u00";
            out += hex[byte >> 4];
            out += hex[byte & 15];
        } else {
            if (ch == '"' || (json && ch == '\\')) {
                out += json ? '\\' : '"';
            }
            out += ch;
        }
    }
    out += '"';
}

std::string encode(std::span<const Module> modules, std::span<const Rank> choices, bool json) {
    if (choices.size() != modules.size()) {
        throw std::invalid_argument("expected one rank per module");
    }
    std::string out = json ? "[" : "module,rank,parameters,bytes,error\r\n";
    for (std::size_t i = 0; i < modules.size(); ++i) {
        const auto& module = modules[i];
        const auto rank = choices[i];
        const auto c = cost(module, rank);
        const auto k = std::lower_bound(ranks.begin(), ranks.end(), rank) - ranks.begin();
        const auto error = module.errors[k];
        if (!std::isfinite(error) || error < 0) {
            throw std::invalid_argument("invalid residual error");
        }
        if (json) {
            if (i) {
                out += ',';
            }
            out += "{\"module\":";
        }
        append_name(out, module.name, json);
        out += json ? ",\"rank\":" : ",";
        append_number(out, rank);
        out += json ? ",\"parameters\":" : ",";
        append_number(out, c.parameters);
        out += json ? ",\"bytes\":" : ",";
        append_number(out, c.bytes);
        out += json ? ",\"error\":" : ",";
        append_number(out, error);
        out += json ? "}" : "\r\n";
    }
    if (json) {
        out += ']';
    }
    return out;
}

} // namespace

std::string to_json(std::span<const Module> modules, std::span<const Rank> choices) {
    return encode(modules, choices, true);
}

std::string to_csv(std::span<const Module> modules, std::span<const Rank> choices) {
    return encode(modules, choices, false);
}

} // namespace rank_dp
