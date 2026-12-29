#pragma once

#include "ppl_gate/report.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace ppl_gate::json {

template<class T>
constexpr auto names() {
    if constexpr (std::is_same_v<T, Verdict>)
        return std::array{"PASS", "WARN", "FAIL"};
    else if constexpr (std::is_same_v<T, KlMode>)
        return std::array{"full", "top64"};
    else {
        static_assert(std::is_same_v<T, Metric>);
        return std::array{"mean_kl", "p95_kl", "max_kl", "ppl_delta_pct", "mean_jsd",
                          "top1_flip_rate", "top5_flip_rate"};
    }
}

// Use a single field list for both directions of the versioned report format.
template<class Record, class Visit>
void fields(Record& x, Visit visit) {
    using T = std::remove_const_t<Record>;
    if constexpr (std::is_same_v<T, Report>) {
        std::string schema = "ppl_gate.v1";
        visit("schema", schema);
        if (schema != "ppl_gate.v1") throw std::invalid_argument("Unknown report schema");
        visit("candidate", x.candidate);
        visit("suite", x.suite);
        visit("tokens", x.tokens);
        visit("kl_mode", x.kl_mode);
        visit("bootstrap_replicates", x.bootstrap_replicates);
        visit("seed", x.seed);
        visit("overall", x.overall);
        visit("categories", x.categories);
        visit("stages", x.stages);
        visit("ci95", x.ci95);
        visit("checks", x.checks);
        visit("verdict", x.verdict);
    } else if constexpr (std::is_same_v<T, Suite>) {
        visit("prompts", x.prompts);
        visit("stages", x.stages);
    } else if constexpr (std::is_same_v<T, Prompt>) {
        visit("category", x.category);
        visit("name", x.name);
    } else if constexpr (std::is_same_v<T, Token>) {
        visit("vocabulary", x.vocabulary);
        visit("target", x.target);
    } else if constexpr (std::is_same_v<T, Summary>) {
        visit("count", x.count);
        visit("reference_nll", x.reference_nll);
        visit("candidate_nll", x.candidate_nll);
        visit("reference_ppl", x.reference_ppl);
        visit("candidate_ppl", x.candidate_ppl);
        visit("delta_ppl", x.delta_ppl);
        visit("ppl_delta_pct", x.ppl_delta_pct);
        visit("full_kl", x.full_kl);
        visit("top64_kl", x.top64_kl);
        visit("mean_jsd", x.mean_jsd);
        visit("top1_flip_rate", x.top1_flip_rate);
        visit("top5_overlap", x.top5_overlap);
        visit("top5_flip_rate", x.top5_flip_rate);
    } else if constexpr (std::is_same_v<T, Distribution>) {
        visit("mean", x.mean);
        visit("p95", x.p95);
        visit("max", x.maximum);
    } else if constexpr (std::is_same_v<T, Group>) {
        visit("name", x.name);
        visit("summary", x.summary);
    } else if constexpr (std::is_same_v<T, ConfidenceIntervals>) {
        visit("mean_kl", x.mean_kl);
        visit("ppl_delta_pct", x.ppl_delta_pct);
        visit("mean_jsd", x.mean_jsd);
        visit("top1_flip_rate", x.top1_flip_rate);
        visit("top5_flip_rate", x.top5_flip_rate);
    } else if constexpr (std::is_same_v<T, Interval>) {
        visit("lower", x.lower);
        visit("upper", x.upper);
    } else if constexpr (std::is_same_v<T, Rule>) {
        visit("metric", x.metric);
        visit("warn_above", x.warn_above);
        visit("fail_above", x.fail_above);
    } else {
        static_assert(std::is_same_v<T, Check>);
        visit("rule", x.rule);
        visit("observed", x.observed);
        visit("verdict", x.verdict);
    }
}

template<class T> constexpr bool is_vector = false;
template<class T> constexpr bool is_vector<std::vector<T>> = true;

void quote(std::string& out, std::string_view str);

template<class T>
void write(std::string& out, const T& value) {
    if constexpr (std::is_same_v<T, std::string>) {
        quote(out, value);
    } else if constexpr (std::is_enum_v<T>) {
        quote(out, names<T>().at(static_cast<std::size_t>(value)));
    } else if constexpr (std::is_arithmetic_v<T>) {
        if (!std::isfinite(value)) throw std::invalid_argument("Non-finite report value");
        char buf[64];
        const auto result = std::to_chars(buf, buf + sizeof buf, value);
        if (result.ec != std::errc{}) throw std::runtime_error("Number conversion failed");
        out.append(buf, result.ptr);
    } else if constexpr (is_vector<T>) {
        out += '[';
        for (const auto& element : value) {
            if (out.back() != '[') out += ',';
            write(out, element);
        }
        out += ']';
    } else {
        out += '{';
        fields(value, [&](std::string_view key, const auto& field) {
            if (out.back() != '{') out += ',';
            quote(out, key);
            out += ':';
            write(out, field);
        });
        out += '}';
    }
}

class Reader {
public:
    explicit Reader(std::string_view input) : rest_(input) {}

    Report parse() {
        Report report{};
        read(report);
        space();
        if (!rest_.empty()) invalid();
        return report;
    }

private:
    std::string_view rest_;

    [[noreturn]] static void invalid() { throw std::invalid_argument("Invalid report JSON"); }
    void space() { rest_.remove_prefix(std::min(rest_.size(), rest_.find_first_not_of(" \t\r\n"))); }
    bool take(char c) {
        space();
        if (!rest_.starts_with(c)) return false;
        rest_.remove_prefix(1);
        return true;
    }
    void expect(char c) { if (!take(c)) invalid(); }
    char next();
    unsigned hex4();
    std::string string();

    template<class T>
    void number(T& value) {
        space();
        const auto first = rest_.starts_with('-') ? 1u : 0u;
        const auto digit = [&](std::size_t i) {
            return i < rest_.size() && rest_[i] >= '0' && rest_[i] <= '9';
        };
        if (!digit(first) || (rest_[first] == '0' && digit(first + 1))) invalid();
        const char* start = rest_.data();
        const auto result = std::from_chars(start, start + rest_.size(), value);
        if (result.ec != std::errc{} || !std::isfinite(value)) invalid();
        const auto count = static_cast<std::size_t>(result.ptr - start);
        const auto point = rest_.substr(0, count).find('.');
        if (point != std::string_view::npos && !digit(point + 1)) invalid();
        rest_.remove_prefix(count);
    }

    template<class T>
    void read(T& value) {
        if constexpr (std::is_same_v<T, std::string>) {
            value = string();
        } else if constexpr (std::is_enum_v<T>) {
            const auto name = string();
            constexpr auto options = names<T>();
            for (std::size_t i = 0; i < options.size(); ++i) {
                if (name == options[i]) {
                    value = static_cast<T>(i);
                    return;
                }
            }
            invalid();
        } else if constexpr (std::is_arithmetic_v<T>) {
            number(value);
        } else if constexpr (is_vector<T>) {
            expect('[');
            if (take(']')) return;
            do {
                read(value.emplace_back());
            } while (take(','));
            expect(']');
        } else {
            expect('{');
            std::uint64_t seen = 0;
            std::uint64_t bit;
            do {
                const auto key = string();
                expect(':');
                bit = 1;
                const auto previous = seen;
                fields(value, [&](std::string_view name, auto& field) {
                    if (key == name) {
                        if (seen & bit) invalid();
                        read(field);
                        seen |= bit;
                    }
                    bit <<= 1;
                });
                if (seen == previous) invalid();
            } while (take(','));
            expect('}');
            if (seen != bit - 1) invalid();
        }
    }
};

}  // namespace ppl_gate::json
