#pragma once

// Independent reader for the canonical, timestamp-free subset emitted here.
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace test {

using Fields = std::map<std::string, std::string>;

struct Sample {
    std::string name;
    Fields labels;
    std::string value;
};

struct Family {
    std::string name, help, kind;
    std::vector<Sample> samples;
};

inline void require_format(bool condition) {
    if (!condition) {
        throw std::invalid_argument("Invalid exposition");
    }
}

inline std::string_view take(std::string_view& rest, char delimiter) {
    const auto pos = rest.find(delimiter);
    test::require_format(pos != rest.npos);
    const auto token = rest.substr(0, pos);
    rest.remove_prefix(pos + 1);
    return token;
}

inline void consume(std::string_view& rest, std::string_view expected) {
    test::require_format(rest.starts_with(expected));
    rest.remove_prefix(expected.size());
}

inline std::string name_of(std::string_view token, bool label) {
    constexpr std::string_view letters = "_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    test::require_format(!token.empty() && !(label && token.starts_with("__")));
    for (std::size_t i = 0; i < token.size(); ++i) {
        const char c = token[i];
        test::require_format(letters.find(c) != letters.npos || (!label && c == ':') ||
                             (i && c >= '0' && c <= '9'));
    }
    return std::string(token);
}

inline std::string decode(std::string_view& rest, bool quoted, bool open_help = false) {
    std::string result;
    while (!rest.empty()) {
        char c = rest.front();
        rest.remove_prefix(1);
        if (quoted && c == '"') {
            return result;
        }
        test::require_format(!open_help || c != '"');
        if (c == '\\') {
            test::require_format(!rest.empty());
            c = rest.front();
            rest.remove_prefix(1);
            test::require_format(c == '\\' || c == 'n' || ((quoted || open_help) && c == '"'));
            if (c == 'n') {
                c = '\n';
            }
        }
        result += c;
    }
    test::require_format(!quoted);
    return result;
}

template<class T>
T number(std::string_view token) {
    T result{};
    test::require_format(!token.empty());
    const auto end = token.data() + token.size();
    const auto read = std::from_chars(token.data(), end, result);
    test::require_format(read.ec == std::errc{} && read.ptr == end && std::isfinite(result));
    return result;
}

inline Sample parse_sample(std::string_view line) {
    const auto length = line.find_first_of(" {");
    test::require_format(length != line.npos);
    Sample sample{test::name_of(line.substr(0, length), false), {}, {}};
    line.remove_prefix(length);
    if (line.starts_with('{')) {
        line.remove_prefix(1);
        for (;;) {
            auto key = test::name_of(test::take(line, '='), true);
            test::consume(line, "\"");
            auto value = test::decode(line, true);
            test::require_format(sample.labels.emplace(key, value).second);
            if (line.starts_with('}')) {
                line.remove_prefix(1);
                break;
            }
            test::consume(line, ",");
        }
    }
    test::consume(line, " ");
    sample.value = line;
    return sample;
}

inline void validate(const Family& family, bool open) {
    const auto& samples = family.samples;
    test::require_format(!samples.empty());
    std::set<Fields> series;
    for (std::size_t i = 0; i < samples.size();) {
        const auto& first = samples[i];
        if (family.kind != "histogram") {
            const bool counter = family.kind == "counter";
            test::require_format(first.name == family.name + (open && counter ? "_total" : ""));
            test::require_format(series.insert(first.labels).second);
            if (counter) {
                test::number<std::uint64_t>(first.value);
            } else if (first.value != "+Inf" && first.value != "-Inf" && first.value != "NaN") {
                test::number<double>(first.value);
            }
            ++i;
            continue;
        }

        auto keys = first.labels;
        test::require_format(keys.erase("le") == 1 && series.insert(keys).second);
        double previous = -1;
        std::uint64_t cumulative = 0;
        for (;;) {
            test::require_format(i < samples.size());
            const auto& sample = samples[i++];
            auto labels = sample.labels;
            const auto limit = labels.extract("le");
            test::require_format(sample.name == family.name + "_bucket" &&
                                 !limit.empty() && labels == keys);
            const auto hits = test::number<std::uint64_t>(sample.value);
            test::require_format(hits >= cumulative);
            cumulative = hits;
            if (limit.mapped() == "+Inf") {
                break;
            }
            const auto bound = test::number<double>(limit.mapped());
            test::require_format(bound >= 0 && bound > previous);
            previous = bound;
        }
        test::require_format(i + 1 < samples.size());
        const auto& sum = samples[i++];
        const auto& count = samples[i++];
        test::require_format(sum.name == family.name + "_sum" && sum.labels == keys &&
                             test::number<double>(sum.value) >= 0);
        test::require_format(count.name == family.name + "_count" && count.labels == keys &&
                             test::number<std::uint64_t>(count.value) == cumulative);
    }
}

inline std::vector<Family> parse(std::string_view text, bool open = false) {
    std::vector<Family> result;
    if (open) {
        test::require_format(text.ends_with("# EOF\n"));
        text.remove_suffix(6);
    }
    while (!text.empty()) {
        auto help = test::take(text, '\n');
        test::consume(help, "# HELP ");
        Family family;
        family.name = test::name_of(test::take(help, ' '), false);
        family.help = test::decode(help, false, open);
        test::require_format(result.empty() || result.back().name < family.name);
        auto type = test::take(text, '\n');
        test::consume(type, "# TYPE ");
        test::require_format(test::take(type, ' ') == family.name);
        test::require_format(type == "counter" || type == "gauge" || type == "histogram");
        family.kind = type;
        while (!text.empty() && !text.starts_with('#')) {
            family.samples.push_back(test::parse_sample(test::take(text, '\n')));
        }
        test::validate(family, open);
        result.push_back(std::move(family));
    }
    return result;
}

} // namespace test
