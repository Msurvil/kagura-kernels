#include "text.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace prom_metrics::detail {

void validate_name(std::string_view name, bool label) {
    if (name.empty() || (label && name.starts_with("__"))) {
        throw std::invalid_argument("Empty or reserved metric/label name");
    }
    for (std::size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
            (!label && c == ':') || (i > 0 && c >= '0' && c <= '9')) {
            continue;
        }
        throw std::invalid_argument("Invalid metric/label name");
    }
}

namespace {

bool valid_utf8(std::string_view text) {
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 0x80) {
            continue;
        }
        if (first < 0xc2 || first > 0xf4) {
            return false;
        }
        const unsigned extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (text.size() - i < extra) {
            return false;
        }
        const auto second = static_cast<unsigned char>(text[i]);
        // Exclude overlong sequences, surrogate code points and values above U+10FFFF.
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90)) {
            return false;
        }
        for (unsigned j = 0; j < extra; ++j) {
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

std::string escape(std::string_view text, bool escape_quotes) {
    if (!valid_utf8(text)) {
        throw std::invalid_argument("Metric text must be UTF-8");
    }
    std::string result;
    for (const char c : text) {
        if (c == '\n') {
            result += "\\n";
        } else {
            if (c == '\\' || (escape_quotes && c == '"')) {
                result += '\\';
            }
            result += c;
        }
    }
    return result;
}

void append_ticks(std::string& out, std::uint64_t ticks, unsigned decimals, bool force_point) {
    char buffer[24];
    const auto end = std::to_chars(buffer, buffer + sizeof buffer, ticks).ptr;
    const auto size = static_cast<std::size_t>(end - buffer);
    if (decimals == 0) {
        out.append(buffer, size);
    } else {
        if (size > decimals) {
            out.append(buffer, size - decimals);
            out += '.';
            out.append(end - decimals, decimals);
        } else {
            out += "0.";
            out.append(decimals - size, '0');
            out.append(buffer, size);
        }
        while (out.back() == '0') {
            out.pop_back();
        }
        if (out.back() != '.') {
            return;
        }
        out.pop_back();
    }
    if (force_point) {
        out += ".0";
    }
}

void append_double(std::string& out, double value) {
    if (std::isnan(value)) {
        out += "NaN";
    } else if (std::isinf(value)) {
        out += value < 0 ? "-Inf" : "+Inf";
    } else {
        char buffer[64];
        const auto end = std::to_chars(buffer, buffer + sizeof buffer, value,
                                       std::chars_format::general).ptr;
        out.append(buffer, static_cast<std::size_t>(end - buffer));
    }
}

} // namespace prom_metrics::detail
