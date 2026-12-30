#include "check.hpp"
#include "parser.hpp"
#include "prom_metrics/registry.hpp"

#include <limits>
#include <locale>

namespace {
struct CommaPoint : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
}

int main() {
    using namespace prom_metrics;
    std::locale::global(std::locale(std::locale::classic(), new CommaPoint));
    Registry registry;
    auto& latency = registry.add_histogram("time_seconds", "A \"quote\"\\path\nline",
                                           {0, 125, 1000}, {{"id", "a"}}, Scale::milli);
    for (const auto value : {125, 1001, 125, 0}) {
        latency.observe(value);
    }
    const std::string tricky = "first\\n\"line\nsecond\\";
    registry.add_counter("jobs_total", "Done", {{"zone", ""}, {"model", tricky}}).inc(9);
    registry.add_gauge("jobs_active", "Active").set(-1.25);
    std::string output = "old bytes";
    registry.render_prometheus(output);
    const std::string histogram =
        "# HELP time_seconds A \"quote\"\\\\path\\nline\n"
        "# TYPE time_seconds histogram\n"
        "time_seconds_bucket{id=\"a\",le=\"0\"} 1\n"
        "time_seconds_bucket{id=\"a\",le=\"0.125\"} 3\n"
        "time_seconds_bucket{id=\"a\",le=\"1\"} 3\n"
        "time_seconds_bucket{id=\"a\",le=\"+Inf\"} 4\n"
        "time_seconds_sum{id=\"a\"} 1.251\n"
        "time_seconds_count{id=\"a\"} 4\n";
    const std::string jobs = "jobs_total{model=\"first\\\\n\\\"line\\nsecond\\\\\",zone=\"\"} 9\n";
    const std::string active = "# HELP jobs_active Active\n# TYPE jobs_active gauge\njobs_active -1.25\n";
    const auto expected = active + "# HELP jobs_total Done\n# TYPE jobs_total counter\n" + jobs + histogram;
    test::check(output == expected);
    const auto parsed = test::parse(output);
    test::check(parsed.size() == 3);
    test::check(parsed[1].samples.front().labels.at("model") == tricky);
    test::check(parsed[2].help == "A \"quote\"\\path\nline");

    registry.render_prometheus(output, Format::open_metrics);
    auto open_histogram = histogram;
    open_histogram.replace(open_histogram.find("\"quote\""), 7, "\\\"quote\\\"");
    open_histogram.replace(open_histogram.find("\"0\""), 3, "\"0.0\"");
    open_histogram.replace(open_histogram.find("\"1\""), 3, "\"1.0\"");
    test::check(output == "# HELP jobs Done\n# TYPE jobs counter\n" + jobs + active +
                          open_histogram + "# EOF\n");
    const auto open = test::parse(output, true);
    test::check(open.size() == 3 && open[2].help == parsed[2].help);
    registry.render_prometheus(output);
    test::check(output == expected);

    Registry extremes;
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    extremes.add_counter("requests", "Total").inc(maximum);
    extremes.add_histogram("wait", "Wait", {1}, {}, Scale::nano).observe(maximum);
    const auto inf = std::numeric_limits<double>::infinity();
    extremes.add_gauge("a", "Docs").set(inf);
    extremes.add_gauge("b", "Docs").set(-inf);
    extremes.add_gauge("c", "Docs").set(std::numeric_limits<double>::quiet_NaN());
    extremes.add_gauge("d", "Docs").set(std::numeric_limits<double>::max());
    extremes.add_gauge("e", "Docs").set(std::numeric_limits<double>::denorm_min());
    extremes.render_prometheus(output);
    const auto read = test::parse(output);
    test::check(read[0].samples[0].value == "+Inf" && read[1].samples[0].value == "-Inf");
    test::check(read[2].samples[0].value == "NaN");
    test::check(read[5].samples[0].value == "18446744073709551615");
    test::check(read[6].samples[0].labels.at("le") == "0.000000001");
    test::check(read[6].samples[2].value == "18446744073.709551615");
}
