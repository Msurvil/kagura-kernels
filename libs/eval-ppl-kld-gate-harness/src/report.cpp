#include "gate_internal.hpp"
#include "json.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace ppl_gate {
namespace {

void validate_utf8(std::string_view str) {
    for (std::size_t i = 0; i < str.size();) {
        const auto lead = static_cast<unsigned char>(str[i++]);
        if (lead < 0x80) continue;
        if (lead < 0xc2 || lead > 0xf4) throw std::invalid_argument("Invalid UTF-8");
        const unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        unsigned code = lead & (0x3f >> count);
        for (unsigned j = 0; j < count; ++j) {
            if (i == str.size() || (str[i] & 0xc0) != 0x80)
                throw std::invalid_argument("Invalid UTF-8 continuation");
            code = (code << 6) | (str[i++] & 0x3f);
        }
        if ((count == 2 && code < 0x800) || (count == 3 && code < 0x10000) ||
            code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
            throw std::invalid_argument("Invalid Unicode scalar");
    }
}

void append_utf8(std::string& target, unsigned code) {
    if (code < 0x80) {
        target += static_cast<char>(code);
        return;
    }
    if (code >= 0x10000) {
        target += static_cast<char>(0xf0 | (code >> 18));
        target += static_cast<char>(0x80 | ((code >> 12) & 63));
    } else if (code >= 0x800) {
        target += static_cast<char>(0xe0 | (code >> 12));
    }
    if (code >= 0x800)
        target += static_cast<char>(0x80 | ((code >> 6) & 63));
    else
        target += static_cast<char>(0xc0 | (code >> 6));
    target += static_cast<char>(0x80 | (code & 63));
}

void validate_summary(const Summary& s, std::size_t expected) {
    const auto rate = [](double x) { return x >= 0 && x <= 1; };
    const auto valid_kl = [](Distribution d) {
        return d.mean >= 0 && d.p95 >= 0 && d.p95 <= d.maximum;
    };
    if (s.count != expected || s.reference_nll < 0 || s.candidate_nll < 0 ||
        s.reference_ppl < 1 || s.candidate_ppl < 1 || s.ppl_delta_pct < -100 ||
        !valid_kl(s.full_kl) || !valid_kl(s.top64_kl) || !rate(s.mean_jsd) ||
        !rate(s.top1_flip_rate) || !rate(s.top5_flip_rate) || !rate(s.top5_overlap))
        throw std::invalid_argument("Invalid report summary");
}

void validate_report(const Report& report) {
    const auto& suite = report.suite;
    detail::validate_suite(suite);
    if ((report.kl_mode != KlMode::full && report.kl_mode != KlMode::top64) ||
        report.candidate.empty() || !report.bootstrap_replicates || report.checks.empty() ||
        report.tokens.size() != suite.prompts.size() * suite.stages.size() ||
        report.stages.size() != suite.stages.size())
        throw std::invalid_argument("Incomplete report");
    for (const auto& token : report.tokens)
        if (token.target >= token.vocabulary) throw std::invalid_argument("Invalid token");
    validate_summary(report.overall, report.tokens.size());
    for (std::size_t i = 0; i < suite.stages.size(); ++i) {
        if (report.stages[i].name != suite.stages[i]) throw std::invalid_argument("Stage mismatch");
        validate_summary(report.stages[i].summary, suite.prompts.size());
    }
    std::vector<std::string_view> names;
    for (const auto& prompt : suite.prompts) {
        if (std::find(names.begin(), names.end(), prompt.category) == names.end())
            names.push_back(prompt.category);
    }
    if (names.size() != report.categories.size()) throw std::invalid_argument("Category count mismatch");
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i] != report.categories[i].name) throw std::invalid_argument("Category mismatch");
        const auto count = std::count_if(suite.prompts.begin(), suite.prompts.end(),
            [&](const Prompt& p) { return p.category == names[i]; });
        validate_summary(report.categories[i].summary, count * suite.stages.size());
    }
    json::fields(report.ci95, [](std::string_view, Interval interval) {
        if (interval.lower > interval.upper) throw std::invalid_argument("Reversed confidence interval");
    });
    auto worst = Verdict::pass;
    for (const auto& check : report.checks) {
        const auto expected = detail::assess(check.rule, report.overall, report.kl_mode);
        if (expected.verdict != check.verdict || expected.observed != check.observed)
            throw std::invalid_argument("Inconsistent gate check");
        worst = std::max(worst, check.verdict);
    }
    if (worst != report.verdict) throw std::invalid_argument("Inconsistent gate verdict");
}

std::string escape_cell(std::string_view name) {
    std::string cell;
    for (const char c : name) {
        switch (c) {
            case '<': cell += "&lt;"; break;
            case '>': cell += "&gt;"; break;
            case '&': cell += "&amp;"; break;
            case '|': case '\\': case '*': case '_': case '`':
                cell += '\\';
                cell += c;
                break;
            default: cell += static_cast<unsigned char>(c) < 32 ? ' ' : c;
        }
    }
    return cell;
}

}  // namespace

void json::quote(std::string& out, std::string_view str) {
    validate_utf8(str);
    constexpr char hex[] = "0123456789abcdef";
    out += '"';
    for (const unsigned char c : str) {
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += static_cast<char>(c);
        }
    }
    out += '"';
}

char json::Reader::next() {
    if (rest_.empty()) invalid();
    const auto c = rest_.front();
    rest_.remove_prefix(1);
    return c;
}

unsigned json::Reader::hex4() {
    unsigned code = 0;
    for (int i = 0; i < 4; ++i) {
        const char c = next();
        code <<= 4;
        if (c >= '0' && c <= '9') code += c - '0';
        else if (c >= 'a' && c <= 'f') code += c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') code += c - 'A' + 10;
        else invalid();
    }
    return code;
}

std::string json::Reader::string() {
    expect('"');
    std::string result;
    while (true) {
        const auto c = next();
        if (c == '"') break;
        if (static_cast<unsigned char>(c) < 32) invalid();
        if (c != '\\') {
            result += c;
            continue;
        }
        const char escape = next();
        switch (escape) {
            case '"': case '\\': case '/': result += escape; break;
            case 'b': result += '\b'; break;
            case 'f': result += '\f'; break;
            case 'n': result += '\n'; break;
            case 'r': result += '\r'; break;
            case 't': result += '\t'; break;
            case 'u': {
                auto code = hex4();
                if (code >= 0xd800 && code <= 0xdbff) {
                    if (next() != '\\' || next() != 'u') invalid();
                    const auto low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) invalid();
                    code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                } else if (code >= 0xdc00 && code <= 0xdfff) {
                    invalid();
                }
                append_utf8(result, code);
                break;
            }
            default: invalid();
        }
    }
    validate_utf8(result);
    return result;
}

std::string to_json(const Report& report) {
    validate_report(report);
    std::string out;
    json::write(out, report);
    return out;
}

Report from_json(std::string_view json_text) {
    auto report = json::Reader(json_text).parse();
    validate_report(report);
    return report;
}

void save_json(const Report& report, const std::filesystem::path& path) {
    const auto data = to_json(report);
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file << data << '\n';
    file.close();
}

Report load_json(const std::filesystem::path& path) {
    std::ifstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    std::ostringstream contents;
    contents << file.rdbuf();
    return from_json(contents.str());
}

std::string comparison_markdown(std::span<const Report> reports) {
    if (reports.empty()) throw std::invalid_argument("Expected a baseline");
    const auto& baseline = reports.front();
    std::ostringstream table;
    table.imbue(std::locale::classic());
    table << std::setprecision(8) << "| Metric |";
    for (const auto& r : reports) {
        validate_report(r);
        if (r.suite != baseline.suite || r.tokens != baseline.tokens)
            throw std::invalid_argument("Reports cover different samples");
        table << ' ' << escape_cell(r.candidate) << " |";
    }
    table << "\n|:---|";
    for (std::size_t i = 0; i < reports.size(); ++i) table << "---:|";
    table << '\n';
    auto row = [&](std::string_view label, auto field) {
        table << "| " << label << " |";
        for (const auto& report : reports) table << ' ' << field(report) << " |";
        table << '\n';
    };
    auto interval = [&](std::string_view label, Interval ConfidenceIntervals::*member) {
        table << "| " << label << " |";
        for (const auto& report : reports) {
            const auto ci = report.ci95.*member;
            table << " [" << ci.lower << ", " << ci.upper << "] |";
        }
        table << '\n';
    };
    row("Verdict", [](const Report& r) { return json::names<Verdict>()[static_cast<int>(r.verdict)]; });
    row("Samples", [](const Report& r) { return r.overall.count; });
    row("Reference PPL", [](const Report& r) { return r.overall.reference_ppl; });
    row("Candidate PPL", [](const Report& r) { return r.overall.candidate_ppl; });
    row("Delta PPL", [](const Report& r) { return r.overall.delta_ppl; });
    row("Delta PPL (%)", [](const Report& r) { return r.overall.ppl_delta_pct; });
    interval("Delta PPL (%) 95% CI", &ConfidenceIntervals::ppl_delta_pct);
    row("PPL vs first candidate", [&](const Report& r) {
        return r.overall.candidate_ppl - baseline.overall.candidate_ppl;
    });
    for (const auto mode : {KlMode::full, KlMode::top64}) {
        const std::string label = mode == KlMode::full ? "Full KL " : "Top-64 KL ";
        const auto member = mode == KlMode::full ? &Summary::full_kl : &Summary::top64_kl;
        row(label + "mean", [&](const Report& r) { return (r.overall.*member).mean; });
        row(label + "p95", [&](const Report& r) { return (r.overall.*member).p95; });
        row(label + "max", [&](const Report& r) { return (r.overall.*member).maximum; });
    }
    row("Gated KL", [](const Report& r) { return json::names<KlMode>()[static_cast<int>(r.kl_mode)]; });
    interval("Mean gated KL 95% CI", &ConfidenceIntervals::mean_kl);
    row("Mean JSD", [](const Report& r) { return r.overall.mean_jsd; });
    row("Top-1 flip rate", [](const Report& r) { return r.overall.top1_flip_rate; });
    row("Top-5 overlap", [](const Report& r) { return r.overall.top5_overlap; });
    row("Top-5 flip rate", [](const Report& r) { return r.overall.top5_flip_rate; });
    return table.str();
}

}  // namespace ppl_gate
