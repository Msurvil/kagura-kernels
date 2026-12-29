// SPDX-License-Identifier: MIT
#include <smocc/ptxas.hpp>

#include <algorithm>
#include <charconv>
#include <limits>

namespace smocc {

std::string_view name(ParseCode code) noexcept {
    switch (code) {
    case ParseCode::entry: return "entry";
    case ParseCode::end: return "end";
    case ParseCode::empty: return "empty log or missing resource report";
    case ParseCode::malformed: return "malformed resource report";
    case ParseCode::missing_registers: return "missing register report";
    case ParseCode::unsupported_arch: return "unsupported architecture";
    case ParseCode::assembly_error: return "assembly failed";
    }
    return "unknown";
}

namespace {
using View = std::string_view;
constexpr View whitespace = " \t\r\n";
constexpr View compile_prefix = "Compiling entry function";
constexpr View properties_prefix = "Function properties for";

View trim(View s) noexcept {
    const auto start = s.find_first_not_of(whitespace);
    if (start == View::npos) return {};
    return s.substr(start, s.find_last_not_of(whitespace) - start + 1);
}

bool consume(View& s, View token) noexcept {
    if (!s.starts_with(token)) return false;
    s = trim(s.substr(token.size()));
    return true;
}

bool starts_word(View s, View word) noexcept {
    return s.starts_with(word) && (s.size() == word.size() ||
           whitespace.find(s[word.size()]) != View::npos);
}

bool usage(View s) noexcept {
    return starts_word(s, "Used") || starts_word(s, "used");
}

View quoted(View& s) noexcept {
    if (s.empty() || (s.front() != '\'' && s.front() != '"')) return {};
    const auto end = s.find(s.front(), 1);
    if (end == View::npos) return {};
    const auto part = s.substr(1, end - 1);
    s = trim(s.substr(end + 1));
    return part;
}

ParseCode header(View s, Entry& e) noexcept {
    e.function = quoted(s);
    if (e.function.empty() || !consume(s, "for")) return ParseCode::malformed;
    auto target = quoted(s);
    if (target.empty() || !s.empty()) return ParseCode::malformed;
    if (target == "sm_120a" || target == "sm_120f") target = "sm_120";
    e.arch = parse_arch(target);
    return e.arch ? ParseCode::entry : ParseCode::unsupported_arch;
}

enum Field : unsigned {
    registers = 1, barriers = 2, smem = 4, lmem = 8, stack = 16,
    cumulative = 32, stores = 64, loads = 128
};

bool field(View part, Kernel& k, unsigned& seen) noexcept {
    if (usage(part)) part = trim(part.substr(4));
    // Older reports can include a base + extra allocation in bytes.
    std::uint64_t value = 0;
    for (;;) {
        if (part.empty()) return false;
        std::uint64_t n{};
        const auto [p, ec] = std::from_chars(part.data(), part.data() + part.size(), n);
        if (ec != std::errc{} || n > (std::numeric_limits<std::uint64_t>::max)() - value)
            return false;
        value += n;
        part.remove_prefix(static_cast<std::size_t>(p - part.data()));
        if (part.empty() || (part.front() != '+' && whitespace.find(part.front()) == View::npos))
            return false;
        part = trim(part);
        if (!consume(part, "+")) break;
    }

    unsigned bit;
    if (part == "registers" || part == "register") {
        if (value > (std::numeric_limits<std::uint32_t>::max)()) return false;
        k.registers_per_thread = static_cast<std::uint32_t>(value);
        bit = registers;
    } else if (part == "barriers" || part == "barrier") {
        if (value > (std::numeric_limits<std::uint32_t>::max)()) return false;
        k.barriers = static_cast<std::uint32_t>(value);
        bit = barriers;
    } else {
        if (starts_word(part, "bytes")) part = trim(part.substr(5));
        else if (starts_word(part, "byte")) part = trim(part.substr(4));
        else return false;
        if (part == "smem") {
            k.smem_bytes = value;
            bit = smem;
        } else if (part == "lmem") {
            k.lmem_bytes = value;
            bit = lmem;
        } else if (part == "stack frame" || part == "cumulative stack size") {
            k.stack_bytes = std::max(k.stack_bytes, value);
            bit = part == "stack frame" ? stack : cumulative;
        } else if (part == "spill stores" || part == "spill store") {
            k.spill_store_bytes = value;
            bit = stores;
        } else if (part == "spill loads" || part == "spill load") {
            k.spill_load_bytes = value;
            bit = loads;
        } else {
            return (part.starts_with("cmem[") && part.ends_with(']')) ||
                   part == "cmem" || part == "gmem" ||
                   part == "bmem" || part == "texture" || part == "constant memory";
        }
    }
    if (seen & bit) return false;
    seen |= bit;
    return true;
}

bool resources(View s, Kernel& k, unsigned& seen) noexcept {
    for (;;) {
        const auto comma = s.find(',');
        if (!field(trim(s.substr(0, comma)), k, seen)) return false;
        if (comma == View::npos) return true;
        s = s.substr(comma + 1);
    }
}

bool is_resource_line(View s) noexcept {
    return usage(s) ||
           s.find("stack frame") != View::npos || s.find("spill ") != View::npos ||
           s.find("cumulative stack") != View::npos || s.find(" lmem") != View::npos ||
           s.find(" smem") != View::npos || s.ends_with("\tlmem") || s.ends_with("\tsmem");
}
} // namespace

ParseCode PtxasParser::next(Entry& entry) noexcept {
    entry = {};
    bool compiled = false;
    unsigned seen = 0;
    while (!rest_.empty()) {
        const auto newline = rest_.find('\n');
        auto s = trim(rest_.substr(0, newline));
        const auto prefix = s.find("ptxas");
        if (prefix != View::npos && starts_word(s.substr(prefix), "ptxas")) {
            s = trim(s.substr(prefix + 5));
            const auto colon = s.find(':');
            const auto kind = trim(s.substr(0, colon));
            if (kind.ends_with("error") || kind == "fatal") {
                ++line_;
                return ParseCode::assembly_error;
            }
            s = kind == "info" && colon != View::npos ? trim(s.substr(colon + 1)) : View{};
        }

        const bool compiling = consume(s, compile_prefix);
        const bool properties = !compiling && consume(s, properties_prefix);
        // Leave the next entry's first line for the following call.
        if ((seen & registers) && (compiling || properties || usage(s))) break;
        ++line_;
        rest_.remove_prefix(newline == View::npos ? rest_.size() : newline + 1);

        if (compiling) {
            if (compiled) return ParseCode::missing_registers;
            // Device functions can have properties but no entry-point report.
            entry = {};
            seen = 0;
            const auto code = header(s, entry);
            if (code != ParseCode::entry) return code;
            compiled = true;
        } else if (properties) {
            if (s.starts_with('\'') || s.starts_with('"')) {
                const auto symbol = quoted(s);
                if (!s.empty()) return ParseCode::malformed;
                s = symbol;
            }
            if (s.empty()) return ParseCode::malformed;
            if (!compiled) {
                entry = {};
                entry.function = s;
                seen = 0;
            } else if (s != entry.function) {
                return ParseCode::missing_registers;
            }
        } else if (is_resource_line(s)) {
            if (!resources(s, entry.kernel, seen)) return ParseCode::malformed;
        }
    }
    if (seen & registers) {
        produced_ = true;
        return ParseCode::entry;
    }
    if (compiled) return ParseCode::missing_registers;
    return produced_ ? ParseCode::end : ParseCode::empty;
}

} // namespace smocc
