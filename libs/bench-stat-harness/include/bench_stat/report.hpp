#pragma once

#include "bench_stat/runner.hpp"

#include <string_view>

namespace bench_stat {

using Report = std::vector<Benchmark>;

struct ComparisonOptions {
    double threshold_percent = 3.0;
    FilterOptions filter{};
    BootstrapOptions bootstrap{};
};

enum class Verdict { pass, fail, added, removed };

struct ComparisonRow {
    std::string name;
    std::optional<SampleStats> baseline, candidate;
    std::optional<MannWhitneyResult> test;
    std::optional<double> delta_percent; // undefined when baseline median is zero
    Verdict verdict;
};

struct Comparison {
    ComparisonOptions options;
    std::vector<ComparisonRow> rows;
    [[nodiscard]] bool has_regressions() const;
};

Comparison compare_reports(const Report& baseline, const Report& candidate,
                           ComparisonOptions options = {});
std::string to_json(const Report& report);
std::string to_json(const Comparison& comparison);
Report report_from_json(std::string_view json);
std::string to_markdown(const Report& report);
std::string to_markdown(const Comparison& comparison);

} // namespace bench_stat
