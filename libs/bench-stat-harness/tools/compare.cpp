#include <bench_stat/bench_stat.hpp>

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace {
bench_stat::Report load(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open input report");
    const std::string json{std::istreambuf_iterator<char>(file), {}};
    return bench_stat::report_from_json(json);
}

bench_stat::FilterMode parse_filter(std::string_view value) {
    using enum bench_stat::FilterMode;
    if (value == "none") return none;
    if (value == "percentile") return percentile;
    if (value == "mad") return mad;
    if (value == "both") return percentile_and_mad;
    throw std::invalid_argument("expected filter none, percentile, mad or both");
}

void usage(std::ostream& out) {
    out << "Usage: bench_stat_compare BEFORE.json AFTER.json [--json] [--threshold PERCENT]"
           " [--filter none|percentile|mad|both]\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    if (argc < 3) {
        usage(std::cerr);
        return 2;
    }
    bool json = false;
    bench_stat::ComparisonOptions options;
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--json") json = true;
        else if (arg == "--threshold" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, options.threshold_percent);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                throw std::invalid_argument("expected a numeric threshold in percent");
            }
        } else if (arg == "--filter" && i + 1 < argc) {
            options.filter.mode = parse_filter(argv[++i]);
        } else {
            usage(std::cerr);
            return 2;
        }
    }

    const auto comparison = bench_stat::compare_reports(load(argv[1]), load(argv[2]), options);
    if (json) std::cout << bench_stat::to_json(comparison) << '\n';
    else std::cout << bench_stat::to_markdown(comparison);
    return comparison.has_regressions() ? 1 : 0;
} catch (const std::exception& error) {
    std::cerr << "bench_stat_compare: " << error.what() << '\n';
    return 2;
}
