#include "reports.hpp"

#include <limits>

namespace reward_core::detail {
namespace {
constexpr Report malformed{CodeError::malformed};
constexpr Report inconsistent{CodeError::inconsistent};

struct Counts {
    std::uint32_t tests = 0;
    std::uint32_t failures = 0;
    std::uint32_t errors = 0;
    std::uint32_t skipped = 0;
};

struct Element {
    std::string_view name;
    Counts counts;
    Counts children;
    unsigned seen = 0;
    bool has_suites = false;

    bool suite() const noexcept { return name == "testsuite" || name == "testsuites"; }
};

struct Field {
    std::string_view attribute;
    std::uint32_t Counts::*member;
    unsigned bit;
};
constexpr Field fields[] = {
    {"tests", &Counts::tests, 1}, {"failures", &Counts::failures, 2},
    {"errors", &Counts::errors, 4}, {"skipped", &Counts::skipped, 8}
};

std::string_view read_name(std::string_view& xml) noexcept {
    if (xml.empty() || !(letter(xml.front()) || xml.front() == '_')) return {};
    std::size_t length = 1;
    while (length < xml.size()) {
        const char c = xml[length];
        if (!letter(c) && !digit(c) && c != '-' && c != '_' && c != ':' && c != '.') break;
        ++length;
    }
    const auto name = xml.substr(0, length);
    xml.remove_prefix(length);
    return name;
}

bool attributes(std::string_view& xml, Element& element) noexcept {
    while (!xml.empty() && space(xml.front())) {
        skip_space(xml);
        if (xml.starts_with('>') || xml.starts_with('/')) break;
        const auto key = read_name(xml);
        skip_space(xml);
        if (key.empty() || !consume(xml, "=")) return false;
        skip_space(xml);
        if (xml.empty() || (xml.front() != '\'' && xml.front() != '"')) return false;
        const char quote = xml.front();
        xml.remove_prefix(1);
        const auto end = xml.find(quote);
        if (end == xml.npos) return false;
        auto value = xml.substr(0, end);
        if (value.find('<') != value.npos) return false;
        xml.remove_prefix(end + 1);
        if (element.suite()) {
            for (const auto& field : fields) {
                if (field.attribute != key) continue;
                if ((element.seen & field.bit) || !count(value, element.counts.*field.member) ||
                    !value.empty()) return false;
                element.seen |= field.bit;
            }
        }
    }
    return true;
}

bool skip_until(std::string_view& xml, std::string_view end) noexcept {
    const auto pos = xml.find(end);
    if (pos == xml.npos) return false;
    xml.remove_prefix(pos + end.size());
    return true;
}

// Each level either supplies a summary or aggregates its child suites.
// A redundant parent count must match the child total for that field.
Report finish(Element& element, Element* parent) noexcept {
    auto& c = element.counts;
    if (element.has_suites) {
        for (const auto& field : fields) {
            const auto sum = element.children.*field.member;
            if ((element.seen & field.bit) && c.*field.member != sum) return inconsistent;
            c.*field.member = sum;
        }
    } else if (!(element.seen & 1U)) {
        return malformed;
    }
    TestSummary tests{c.tests, c.failures, c.skipped};
    if (!consistent(tests) || c.errors > tests.passed()) return inconsistent;
    tests.failed += c.errors;
    if (parent) {
        parent->has_suites = true;
        for (const auto& field : fields) {
            auto& sum = parent->children.*field.member;
            if (c.*field.member > std::numeric_limits<std::uint32_t>::max() - sum)
                return {CodeError::limit};
            sum += c.*field.member;
        }
    }
    return {CodeError::none, tests};
}
} // namespace

Report junit_xml(std::string_view xml) noexcept {
    constexpr std::size_t max_elements = 32;
    Element stack[max_elements];
    std::size_t depth = 0;
    bool closed = false;
    Report result = malformed;
    while (!xml.empty()) {
        if (!consume(xml, "<")) {
            const auto text = xml.substr(0, xml.find('<'));
            if (!depth && !trim(text).empty()) return malformed;
            xml.remove_prefix(text.size());
            continue;
        }
        if (consume(xml, "!--")) {
            if (!skip_until(xml, "-->")) return malformed;
            continue;
        }
        if (consume(xml, "?")) {
            if (!skip_until(xml, "?>")) return malformed;
            continue;
        }
        if (consume(xml, "![CDATA[")) {
            if (!depth || !skip_until(xml, "]]>")) return malformed;
            continue;
        }
        if (closed) return malformed;
        if (consume(xml, "/")) {
            if (!depth || read_name(xml) != stack[depth - 1].name) return malformed;
            skip_space(xml);
            if (!consume(xml, ">")) return malformed;
        } else {
            if (depth == max_elements) return {CodeError::limit};
            auto& node = stack[depth];
            node = {};
            node.name = read_name(xml);
            if (node.name.empty() || (!depth && !node.suite()) ||
                (depth && node.suite() && !stack[depth - 1].suite())) return malformed;
            if (!attributes(xml, node)) return malformed;
            ++depth;
            if (consume(xml, ">")) continue;
            if (!consume(xml, "/>")) return malformed;
        }
        auto& node = stack[--depth];
        if (node.suite()) {
            result = finish(node, depth ? &stack[depth - 1] : nullptr);
            if (!result) return result;
        }
        closed = depth == 0;
    }
    return closed ? result : malformed;
}
} // namespace reward_core::detail
