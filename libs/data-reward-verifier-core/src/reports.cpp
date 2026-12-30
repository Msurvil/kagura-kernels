#include "reports.hpp"

namespace reward_core {
namespace {
using detail::consume;
using detail::count;
using detail::digit;
using detail::skip_space;
using detail::space;
using detail::trim;

constexpr Report malformed{CodeError::malformed};
constexpr Report inconsistent{CodeError::inconsistent};

std::string_view next_line(std::string_view& text) noexcept {
    const auto end = text.find('\n');
    const auto line = trim(text.substr(0, end));
    text.remove_prefix(end == text.npos ? text.size() : end + 1);
    return line;
}

bool token(std::string_view& line, std::string_view word) noexcept {
    if (!line.starts_with(word) ||
        (line.size() > word.size() && !space(line[word.size()]))) return false;
    line.remove_prefix(word.size());
    skip_space(line);
    return true;
}

bool directive(std::string_view text, std::string_view name) noexcept {
    skip_space(text);
    for (char c : name) {
        if (text.empty() || (text.front() != c && text.front() != c + ('a' - 'A'))) return false;
        text.remove_prefix(1);
    }
    return text.empty() || space(text.front());
}

Report tap(std::string_view text) noexcept {
    TestSummary tests;
    std::uint32_t planned = 0;
    bool have_plan = false, terminal_plan = false, version = false, diagnostics = false;
    while (!text.empty()) {
        const bool indented = text.front() == ' ' || text.front() == '\t';
        auto line = next_line(text);
        if (line.starts_with("Bail out!")) return malformed;
        if (diagnostics) {
            if (!indented && !line.empty()) return malformed;
            if (line == "...") diagnostics = false;
            continue;
        }
        if (line.empty() || line.front() == '#') continue;
        if (indented && line == "---" && tests.total) {
            diagnostics = true;
            continue;
        }
        if (line == "TAP version 13" || line == "TAP version 14") {
            if (version || have_plan || tests.total) return malformed;
            version = true;
            continue;
        }
        if (consume(line, "1..")) {
            if (have_plan || !count(line, planned)) return malformed;
            skip_space(line);
            if (!line.empty() && !line.starts_with('#')) return malformed;
            have_plan = true;
            terminal_plan = tests.total != 0;
            continue;
        }
        if (terminal_plan) return inconsistent;
        const bool failed = token(line, "not");
        if (!token(line, "ok")) return malformed;
        ++tests.total;
        if (!line.empty() && digit(line.front())) {
            std::uint32_t index = 0;
            if (!count(line, index) || (!line.empty() && !space(line.front()))) return malformed;
            if (index != tests.total) return inconsistent;
        }
        const auto hash = line.find('#');
        if (hash != line.npos && (directive(line.substr(hash + 1), "SKIP") ||
                                  directive(line.substr(hash + 1), "TODO")))
            ++tests.skipped;
        else if (failed)
            ++tests.failed;
    }
    if (diagnostics) return malformed;
    if (have_plan && planned != tests.total) return inconsistent;
    return {CodeError::none, tests};
}

Report ctest(std::string_view text) noexcept {
    TestSummary tests;
    bool found = false, listing_skipped = false;
    while (!text.empty()) {
        auto line = next_line(text);
        if (line.empty()) continue;
        if (line == "The following tests did not run:") {
            listing_skipped = true;
            continue;
        }
        if (listing_skipped && digit(line.front()) && line.ends_with("(Skipped)")) {
            ++tests.skipped;
            continue;
        }
        if (line.find("tests passed,") == line.npos) continue;
        if (found) return inconsistent;
        std::uint32_t percent = 0;
        if (!count(line, percent) || !consume(line, "% tests passed, ") ||
            !count(line, tests.failed) || !consume(line, " tests failed out of ") ||
            !count(line, tests.total) || !line.empty()) return malformed;
        if (tests.failed > tests.total || percent > 100) return inconsistent;
        if (tests.total) {
            const auto scaled = 100ULL * (tests.total - tests.failed);
            const auto rounded = (scaled + tests.total / 2) / tests.total;
            if ((percent != scaled / tests.total && percent != rounded) ||
                (tests.failed && percent == 100)) return inconsistent;
        }
        found = true;
    }
    if (!found) return malformed;
    if (!detail::consistent(tests)) return inconsistent;
    return {CodeError::none, tests};
}

Report junit_text(std::string_view line) noexcept {
    TestSummary tests;
    std::uint32_t errors = 0;
    if (!consume(line, "Tests run: ") || !count(line, tests.total) ||
        !consume(line, ", Failures: ") || !count(line, tests.failed) ||
        !consume(line, ", Errors: ") || !count(line, errors)) return malformed;
    if (consume(line, ", Skipped: ") && !count(line, tests.skipped)) return malformed;
    if (!line.empty()) return malformed;
    if (!detail::consistent(tests) || errors > tests.passed()) return inconsistent;
    tests.failed += errors;
    return {CodeError::none, tests};
}
} // namespace

Report parse_report(std::string_view text, Format format) noexcept {
    if (text.size() > max_report_bytes) return {CodeError::limit};
    if (text.find('\0') != text.npos) return malformed;
    text = trim(text);
    if (text.empty()) return {CodeError::no_tests};
    if (format == Format::automatic) {
        if (text.front() == '<' || text.starts_with("Tests run:")) format = Format::junit;
        else if (text.starts_with("1..") || text.starts_with("TAP version") ||
                 text.starts_with("ok") || text.starts_with("not ok") || text.starts_with('#'))
            format = Format::tap;
        else if (text.find("tests passed,") != text.npos) format = Format::ctest;
        else format = Format::tap;
    }
    Report report;
    switch (format) {
    case Format::tap: report = tap(text); break;
    case Format::ctest: report = ctest(text); break;
    case Format::junit:
        report = text.front() == '<' ? detail::junit_xml(text) : junit_text(text);
        break;
    default: return malformed;
    }
    if (report && !report.tests.total) return {CodeError::no_tests};
    return report;
}
} // namespace reward_core
