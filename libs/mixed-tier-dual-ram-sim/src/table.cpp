#include <dualram/sweep.hpp>

#include <algorithm>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace dualram {

bool dominates(const Row& a, const Row& b) noexcept {
    if (a.mid_coverage < b.mid_coverage || a.round_ms > b.round_ms) return false;
    const bool better = a.mid_coverage > b.mid_coverage || a.round_ms < b.round_ms;
    // Replay keeps exact byte totals even above the integer precision of double.
    const auto compare_bytes = [better](auto left, auto right) {
        return left < right || (better && left == right);
    };
    if (a.observed && b.observed)
        return compare_bytes(a.observed->cold_bytes, b.observed->cold_bytes);
    return compare_bytes(a.cold_bytes, b.cold_bytes);
}

std::string format_table(std::span<const Row> rows, Format format, bool pareto_only) {
    if (format != Format::CSV && format != Format::Markdown)
        throw std::invalid_argument("unknown table format");
    const bool md = format == Format::Markdown;
    constexpr std::array columns{"K_host_mid", "K_host_low", "host_bytes", "FastCoreMid",
                                 "FastDynLow", "HostMid", "HostLow", "ColdMiss", "mid_coverage",
                                 "cold_bytes", "round_ms", "pareto"};
    const char* sep = md ? " | " : ",";
    const char* start = md ? "| " : "";
    const char* end = md ? " |\n" : "\n";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << start << columns.front();
    for (std::size_t i = 1; i < columns.size(); ++i) out << sep << columns[i];
    out << end;
    if (md) {
        out << '|';
        for (std::size_t i = 0; i < columns.size(); ++i) out << " ---: |";
        out << '\n';
    }
    out << std::setprecision(md ? 6 : 17);
    for (const Row& r : rows) {
        const bool pareto = std::none_of(rows.begin(), rows.end(),
                                        [&](const Row& a) { return dominates(a, r); });
        if (pareto_only && !pareto) continue;
        out << start << r.split.mid << sep << r.split.low << sep << r.host_bytes;
        for (double rate : r.rates) out << sep << rate;
        out << sep << r.mid_coverage << sep;
        if (r.observed) out << r.observed->cold_bytes;
        else out << r.cold_bytes;
        out << sep << r.round_ms << sep << (pareto ? "yes" : "no") << end;
    }
    return out.str();
}

} // namespace dualram
