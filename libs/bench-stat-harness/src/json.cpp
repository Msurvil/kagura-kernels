#include "detail.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace bench_stat {
namespace {

constexpr std::string_view schema = "bench-stat/report-v1";

void check_utf8(std::string_view text) {
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 0x80) continue;
        const int count = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (first < 0xc2 || first > 0xf4 || text.size() - i < static_cast<std::size_t>(count)) {
            throw std::invalid_argument("invalid UTF-8");
        }
        const auto second = static_cast<unsigned char>(text[i]);
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90)) {
            throw std::invalid_argument("invalid UTF-8 code point");
        }
        for (int j = 0; j < count; ++j) {
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) {
                throw std::invalid_argument("invalid UTF-8 continuation");
            }
        }
    }
}

std::string quoted_name(std::string_view name) {
    check_utf8(name);
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (char ch : name) {
        const auto c = static_cast<unsigned char>(ch);
        if (c < 0x20) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else {
            if (ch == '"' || ch == '\\') result += '\\';
            result += ch;
        }
    }
    return result + '"';
}

std::ostringstream json_stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}

void write_stats(std::ostream& out, const SampleStats& s) {
    out << R"({"count":)" << s.count << R"(,"min":)" << s.min << R"(,"max":)" << s.max
        << R"(,"mean":)" << s.mean << R"(,"stddev":)" << s.stddev << R"(,"median":)" << s.median
        << R"(,"p90":)" << s.p90 << R"(,"p95":)" << s.p95 << R"(,"p99":)" << s.p99
        << R"(,"iqr":)" << s.iqr << R"(,"mad":)" << s.mad << R"(,"cv_percent":)" << s.cv_percent
        << R"(,"median_ci":[)" << s.median_ci.low << ',' << s.median_ci.high
        << R"(],"mean_ci":[)" << s.mean_ci.low << ',' << s.mean_ci.high << "]}";
}

void write_optional(std::ostream& out, std::optional<double> value) {
    if (value && std::isfinite(*value)) out << *value;
    else out << "null";
}

// Schema-directed reader. Unknown fields (including cached statistics) are
// checked for JSON syntax and skipped, never used for statistical decisions.
class Reader {
public:
    explicit Reader(std::string_view json) : text_(json) { check_utf8(json); }

    Report read() {
        Report report;
        bool version = false, data = false;
        object([&](const std::string& key) {
            if (key == "schema") version = string() == schema;
            else if (key == "benchmarks") {
                data = true;
                array([&] { report.push_back(benchmark()); });
            } else skip();
        });
        space();
        if (!version || !data || pos_ != text_.size()) fail("expected a complete bench-stat/report-v1 document");
        detail::validate_report(report);
        return report;
    }

private:
    std::string_view text_;
    std::size_t pos_ = 0;

    [[noreturn]] void fail(const char* message) const {
        throw std::invalid_argument("JSON at byte " + std::to_string(pos_) + ": " + message);
    }
    char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
    bool take(char ch) {
        if (peek() != ch) return false;
        ++pos_;
        return true;
    }
    void space() {
        while (take(' ') || take('\t') || take('\r') || take('\n')) {}
    }
    void expect(char ch) {
        space();
        if (!take(ch)) fail("unexpected token");
    }

    template<class Field>
    void object(Field field) {
        expect('{');
        space();
        if (take('}')) return;
        std::set<std::string> keys;
        do {
            const auto key = string();
            if (!keys.insert(key).second) fail("duplicate key");
            expect(':');
            field(key);
            space();
        } while (take(','));
        expect('}');
    }

    template<class Item>
    void array(Item item) {
        expect('[');
        space();
        if (take(']')) return;
        do {
            item();
            space();
        } while (take(','));
        expect(']');
    }

    unsigned hex_unit() {
        const auto digits = text_.substr(pos_, 4);
        unsigned unit = 0;
        const auto end = digits.data() + digits.size();
        const auto parsed = std::from_chars(digits.data(), end, unit, 16);
        if (digits.size() != 4 || parsed.ec != std::errc{} || parsed.ptr != end) {
            fail("invalid Unicode escape");
        }
        pos_ += 4;
        return unit;
    }

    void unicode(std::string& result) {
        unsigned cp = hex_unit();
        if (cp >= 0xd800 && cp <= 0xdbff) {
            if (!take('\\') || !take('u')) fail("missing low surrogate");
            const unsigned low = hex_unit();
            if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
            cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
        } else if (cp >= 0xdc00 && cp <= 0xdfff) fail("unpaired surrogate");

        if (cp < 128) {
            result += static_cast<char>(cp);
            return;
        }
        const int count = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
        const unsigned prefix = count == 1 ? 0xc0 : count == 2 ? 0xe0 : 0xf0;
        result += static_cast<char>(prefix | (cp >> (6 * count)));
        for (int i = count - 1; i >= 0; --i) {
            result += static_cast<char>(0x80 | ((cp >> (6 * i)) & 63));
        }
    }

    std::string string() {
        expect('"');
        std::string result;
        while (!take('"')) {
            if (static_cast<unsigned char>(peek()) < 0x20) fail("unterminated string or control character");
            if (!take('\\')) {
                result += text_[pos_++];
                continue;
            }
            if (pos_ == text_.size()) fail("incomplete escape");
            const char c = text_[pos_++];
            switch (c) {
            case '"': case '/': case '\\': result += c; break;
            case 'b': result += '\b'; break;
            case 'f': result += '\f'; break;
            case 'n': result += '\n'; break;
            case 'r': result += '\r'; break;
            case 't': result += '\t'; break;
            case 'u': unicode(result); break;
            default: fail("invalid escape");
            }
        }
        return result;
    }

    void digits() {
        const auto start = pos_;
        while (peek() >= '0' && peek() <= '9') ++pos_;
        if (pos_ == start) fail("expected digit");
    }

    template<class T>
    T number() {
        space();
        const auto start = pos_;
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
        T result{};
        const auto end = text_.data() + pos_;
        const auto parsed = std::from_chars(text_.data() + start, end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end) fail("invalid or out-of-range number");
        return result;
    }

    void skip(unsigned depth = 0) {
        if (depth > 64) fail("nesting limit exceeded");
        space();
        switch (peek()) {
        case '{': object([&](const auto&) { skip(depth + 1); }); return;
        case '[': array([&] { skip(depth + 1); }); return;
        case '"': string(); return;
        default:
            for (std::string_view literal : {"true", "false", "null"}) {
                if (text_.substr(pos_).starts_with(literal)) {
                    pos_ += literal.size();
                    return;
                }
            }
            number<double>();
        }
    }

    Benchmark benchmark() {
        Benchmark entry{};
        object([&](const std::string& key) {
            if (key == "name") entry.name = string();
            else if (key == "iterations_per_sample") entry.iterations_per_sample = number<std::size_t>();
            else if (key == "samples_ns") array([&] { entry.samples_ns.push_back(number<double>()); });
            else skip();
        });
        return entry;
    }
};

} // namespace

std::string to_json(const Report& report) {
    detail::validate_report(report);
    auto out = json_stream();
    out << R"({"schema":")" << schema << R"(","benchmarks":[)";
    bool first = true;
    for (const auto& entry : report) {
        if (!first) out << ',';
        first = false;
        out << R"({"name":)" << quoted_name(entry.name)
            << R"(,"iterations_per_sample":)" << entry.iterations_per_sample << R"(,"samples_ns":[)";
        for (std::size_t i = 0; i < entry.samples_ns.size(); ++i) {
            if (i) out << ',';
            out << entry.samples_ns[i];
        }
        out << R"(],"stats":)";
        write_stats(out, summarize(entry.samples_ns));
        out << '}';
    }
    out << "]}";
    return out.str();
}

Report report_from_json(std::string_view json) {
    return Reader(json).read();
}

std::string to_json(const Comparison& comparison) {
    auto out = json_stream();
    const auto& options = comparison.options;
    out << R"({"schema":"bench-stat/comparison-v1","threshold_percent":)" << options.threshold_percent
        << R"(,"alpha":0.01,"filter":")" << detail::label(options.filter.mode)
        << '"';
    if (options.filter.mode == FilterMode::percentile || options.filter.mode == FilterMode::percentile_and_mad) {
        out << R"(,"lower":)" << options.filter.lower << R"(,"upper":)" << options.filter.upper;
    }
    if (options.filter.mode == FilterMode::mad || options.filter.mode == FilterMode::percentile_and_mad) {
        out << R"(,"mad_multiplier":)" << options.filter.mad_multiplier;
    }
    out << R"(,"resamples":)" << options.bootstrap.resamples
        << R"(,"seed":")" << options.bootstrap.seed << R"(","has_regressions":)"
        << (comparison.has_regressions() ? "true" : "false") << R"(,"rows":[)";
    bool first = true;
    for (const auto& row : comparison.rows) {
        if (!first) out << ',';
        first = false;
        out << R"({"name":)" << quoted_name(row.name) << R"(,"baseline":)";
        if (row.baseline) write_stats(out, *row.baseline);
        else out << "null";
        out << R"(,"candidate":)";
        if (row.candidate) write_stats(out, *row.candidate);
        else out << "null";
        if (row.test) {
            out << R"(,"u":)" << row.test->u << R"(,"z":)" << row.test->z
                << R"(,"p_value":)" << row.test->p_value << R"(,"exact_p_value":)";
            write_optional(out, row.test->exact_p_value);
            out << R"(,"shift_ns":)" << row.test->shift << R"(,"delta_percent":)";
            write_optional(out, row.delta_percent);
        }
        out << R"(,"verdict":")" << detail::label(row.verdict) << "\"}";
    }
    out << "]}";
    return out.str();
}

} // namespace bench_stat
