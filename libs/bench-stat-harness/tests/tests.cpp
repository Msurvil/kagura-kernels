#include <bench_stat/bench_stat.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace bench_stat;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    "check failed at line " + std::to_string(__LINE__) + " - " #expr); } while (false)

void near(double actual, double expected, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        throw std::runtime_error("expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

template<class F>
void invalid(F function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void stats() {
    const Samples values{7, 11, 1, 9, 3, 5};
    const auto s = summarize(values);
    CHECK(s.count == 6 && s.min == 1 && s.max == 11);
    near(s.mean, 6);
    near(s.stddev, std::sqrt(14.0));
    near(s.median, 6);
    near(s.p90, 10);
    near(s.p95, 10.5);
    near(s.p99, 10.9);
    near(s.iqr, 5);
    near(s.mad, 3);
    near(s.cv_percent, std::sqrt(14.0) * 100 / 6);
    near(quantile(values, 0), 1);
    near(quantile(values, 1), 11);
    near(quantile(Samples{7, 1, 4, 3, 100}, 0.5), 4);
    const auto singleton = summarize(Samples{0});
    CHECK(singleton.stddev == 0 && singleton.cv_percent == 0);
    CHECK(singleton.mean_ci.low == 0 && singleton.median_ci.high == 0);
    const auto offset = summarize(Samples{1e12, 1e12 + 1, 1e12 + 2});
    near(offset.stddev, 1);
    near(summarize(Samples{1e16, 1e16 + 2}).stddev, std::sqrt(2.0));
    invalid([] { summarize({}); });
    invalid([] { summarize(Samples{std::numeric_limits<double>::infinity()}); });
    invalid([] { summarize(Samples{1}, {0}); });
    invalid([&] { quantile(values, std::numeric_limits<double>::quiet_NaN()); });
    invalid([&] { quantile(values, 1.1); });
}

void filters() {
    const Samples x{99, 10, 9, 10, 15, 11, 0, 10, 12};
    CHECK(filter_samples(x, {}) == x);
    CHECK(filter_samples(x, {FilterMode::percentile, 0.125, 0.875}) ==
          Samples({10, 9, 10, 15, 11, 10, 12}));
    CHECK(filter_samples(x, {FilterMode::mad}) == Samples({10, 9, 10, 15, 11, 10, 12}));
    CHECK(filter_samples(x, {FilterMode::percentile_and_mad, 0.125, 0.875, 2}) ==
          Samples({10, 9, 10, 11, 10, 12}));
    CHECK(filter_samples(Samples{8, 8, 9, 8}, {FilterMode::mad}) == Samples(3, 8));
    invalid([&] { filter_samples(x, {FilterMode::percentile, 0.9, 0.2}); });
    invalid([&] { filter_samples(x, {FilterMode::mad, 0, 1, -1}); });
    invalid([] { filter_samples(Samples{1, 2}, {FilterMode::percentile}); });
}

void bootstrap() {
    Samples data{1, 1, 3, 4, 6, 7, 8, 9, 11, 13, 14};
    const auto fixed = summarize(data, {2000, 123});
    near(fixed.mean_ci.low, 50.0 / 11);
    near(fixed.mean_ci.high, 104.0 / 11);
    near(fixed.median_ci.low, 3);
    near(fixed.median_ci.high, 11);
    std::reverse(data.begin(), data.end());
    const auto repeated = summarize(data, {2000, 123});
    CHECK(fixed.mean_ci == repeated.mean_ci && fixed.median_ci == repeated.median_ci);
    CHECK(fixed.mean_ci != summarize(data, {2000, 42}).mean_ci);

    std::mt19937 rng(831);
    int covered_mean = 0, covered_median = 0;
    constexpr int trials = 80;
    for (int trial = 0; trial < trials; ++trial) {
        Samples sample(51);
        for (double& x : sample) x = 95 + 10.0 * static_cast<double>(rng()) / static_cast<double>(rng.max());
        const auto s = summarize(sample);
        if (s.mean_ci.low <= 100 && s.mean_ci.high >= 100) ++covered_mean;
        if (s.median_ci.low <= 100 && s.median_ci.high >= 100) ++covered_median;
        if (trial == 0) {
            for (double& x : sample) x += 5;
            const auto shifted = summarize(sample);
            near(shifted.mean_ci.low - s.mean_ci.low, 5);
            near(shifted.median_ci.high - s.median_ci.high, 5);
            CHECK(shifted.median_ci.low > s.median_ci.high);
            CHECK(shifted.mean_ci.low > s.mean_ci.high);
        }
    }
    std::cout << "95% CI coverage over " << trials << " draws: mean " << covered_mean
              << ", median " << covered_median << '\n';
    CHECK(covered_mean >= 68 && covered_mean < trials);
    CHECK(covered_median >= 68 && covered_median < trials);
}

void ranks() {
    // Counts below are from enumerating the label assignments with absolute
    // rank-sum deviation at least as large as observed, including ties.
    const auto separated = mann_whitney_u(Samples{1, 2, 3}, Samples{4, 5, 6});
    near(separated.u, 0);
    near(separated.p_value, 0.0808555983700523);
    near(separated.exact_p_value.value(), 2.0 / 20);
    near(separated.shift, 3);

    const Samples x{1, 2, 2, 3}, y{2, 3, 4, 4};
    const auto tied = mann_whitney_u(x, y);
    near(tied.u, 2.5);
    near(tied.p_value, 0.13416918012812581);
    near(tied.exact_p_value.value(), 14.0 / 70);
    near(tied.shift, 1);
    const auto reversed = mann_whitney_u(y, x);
    near(reversed.u, 16 - tied.u);
    near(reversed.z, -tied.z);
    near(reversed.p_value, tied.p_value);
    near(reversed.shift, -tied.shift);

    const auto unequal = mann_whitney_u(Samples{1, 3, 5, 7}, Samples{2, 4, 8});
    near(unequal.p_value, 0.8596837951986662);
    near(unequal.exact_p_value.value(), 30.0 / 35);
    const auto constant = mann_whitney_u(Samples(16, 2), Samples(16, 2));
    near(constant.u, 128);
    near(constant.p_value, 1);
    near(constant.exact_p_value.value(), 1);
    CHECK(!mann_whitney_u(Samples(16, 1), Samples(17, 2)).exact_p_value);
    invalid([&] { mann_whitney_u({}, x); });

    // Independent quadratic check of both U and the implicit shift selection.
    std::mt19937 rng(795);
    for (int trial = 0; trial < 150; ++trial) {
        Samples a(1 + rng() % 25), b(1 + rng() % 25), differences;
        for (double& v : a) v = static_cast<double>(rng() % 15) / 3;
        for (double& v : b) v = static_cast<double>(rng() % 15) / 3;
        double u = 0;
        for (double left : a) {
            for (double right : b) {
                differences.push_back(right - left);
                u += left > right ? 1 : left == right ? 0.5 : 0;
            }
        }
        const auto test = mann_whitney_u(a, b);
        near(test.u, u);
        near(test.shift, quantile(differences, 0.5));
    }
}

void regression() {
    Samples noise;
    for (int i = -40; i <= 40; ++i) noise.push_back(100 + i * 0.025);
    Samples shifted = noise;
    for (double& x : shifted) x += 5;
    auto noisy = noise;
    noisy.back() = 1e6;
    const Report before{{"control", 50, noise}, {"kernel", 12, noise}, {"old", 1, {1}}};
    const Report after{{"new", 1, {1}}, {"kernel", 10, shifted}, {"control", 50, noisy}};
    const auto comparison = compare_reports(before, after);
    CHECK(comparison.has_regressions());
    CHECK(comparison.rows.size() == 4);
    CHECK(comparison.rows[0].verdict == Verdict::pass);
    const auto& row = comparison.rows[1];
    CHECK(row.name == "kernel" && row.verdict == Verdict::fail);
    near(row.delta_percent.value(), 5);
    CHECK(row.test->p_value < 0.01);
    CHECK(comparison.rows[2].verdict == Verdict::removed);
    CHECK(comparison.rows[3].verdict == Verdict::added);
    CHECK(!compare_reports(before, after, {5}).has_regressions()); // strict threshold
    const auto boundary = compare_reports({{"a", 1, Samples(20, 100)}},
                                          {{"a", 1, Samples(20, 107)}}, {7});
    CHECK(!boundary.has_regressions() && boundary.rows.front().test->p_value < 0.01);
    CHECK(!compare_reports(after, before).has_regressions()); // speedup
    const auto filtered = compare_reports(before, after, {3, {FilterMode::mad}});
    CHECK(filtered.rows[0].candidate->count == 80 && filtered.has_regressions());

    const auto small = compare_reports({{"a", 1, {100, 100}}}, {{"a", 1, {110, 110}}});
    CHECK(*small.rows[0].delta_percent > 3 && !small.has_regressions());
    const auto zero = compare_reports({{"a", 1, Samples(20, 0)}}, {{"a", 1, Samples(20, 1)}});
    CHECK(zero.has_regressions() && !zero.rows[0].delta_percent);
    CHECK(to_json(zero).find(R"("delta_percent":null)") != std::string::npos);
    CHECK(to_markdown(comparison).find("+5.00%") != std::string::npos);
    CHECK(to_json(comparison).find(R"("has_regressions":true)") != std::string::npos);
    invalid([&] { compare_reports(before, after, {-1}); });
    invalid([&] { compare_reports({before[0], before[0]}, after); });
}

void runner() {
    using namespace std::chrono_literals;
    BenchRunner bounded({0ns, 1s, 1ns, 4, 5, 17});
    std::size_t calls = 0;
    const auto result = bounded.run("bounded", [&] { return ++calls; });
    CHECK(result.iterations_per_sample == 17 && result.samples_ns.size() == 4);
    CHECK(calls > 4 * 17); // calibration excluded
    const auto maximum = BenchRunner({0ns, 1ns, 10s, 1, 7, 1}).run("void", [&] { ++calls; });
    CHECK(maximum.samples_ns.size() == 7 && maximum.iterations_per_sample == 1);
    const auto adaptive = BenchRunner({1ms, 50us, 2ms, 3, 50, 1'000'000})
        .run("adaptive", [&] { return std::array{calls++, calls}; });
    CHECK(adaptive.samples_ns.size() >= 3 && adaptive.samples_ns.size() <= 50);
    CHECK(adaptive.iterations_per_sample > 1 && adaptive.iterations_per_sample <= 1'000'000);
    for (double x : adaptive.samples_ns) CHECK(x >= 0 && std::isfinite(x));
    invalid([] { BenchRunner bad({0ns, 0ns}); });
    invalid([] { BenchRunner bad({0ns, 1ms, 1ms, 4, 3}); });
    invalid([&] { bounded.run("", [] {}); });
}

void json() {
    const Report report{{"a|b\n\t\"\\*", 42, {0, 0.12345678901234567, 1e-12, 1e8}},
                        {"next", 12, {2, 1, 4, 3}}};
    const auto encoded = to_json(report);
    CHECK(report_from_json(encoded) == report);
    CHECK(to_json(report_from_json(encoded)) == encoded);
    CHECK(to_markdown(report).find("a&#124;b<br>") != std::string::npos);
    const auto alternate = report_from_json(R"({
        "benchmarks": [ { "samples_ns":[1.25e+2, 0.2], "iterations_per_sample": 42,
                          "stats":{"median":1}, "name":"\u00e9\ud83d\ude80" } ],
        "extra": [true,false,null,{}], "schema":"bench-stat/report-v1" })");
    CHECK(alternate[0].name == "\xc3\xa9\xf0\x9f\x9a\x80");
    near(alternate[0].samples_ns.front(), 125);
    CHECK(report_from_json(to_json(alternate)) == alternate);
    CHECK(report_from_json(to_json(Report{})).empty());
    for (const auto& bad : {"", "{}", "null", "[]", "{\"key\":\"\\ud800\"}",
                            "{\"key\":false,\"key\":true}", "{\"x\":[1,]}"}) {
        invalid([&] { report_from_json(bad); });
    }
    for (const auto& number : {"1.", "01", "+1", "1e", "1e999", "NaN", "-1", "null", ""}) {
        const std::string prefix = R"({"schema":"bench-stat/report-v1","benchmarks":[{"name":"a","iterations_per_sample":1,"samples_ns":[)";
        invalid([&] { report_from_json(prefix + number + "]}]}"); });
    }
    invalid([&] { report_from_json(encoded + "junk"); });
    invalid([&] { report_from_json(encoded.substr(0, encoded.size() - 1)); });
    invalid([] { to_json(Report{{"invalid", 0, {1}}}); });
    invalid([] { to_json(Report{{"\xff", 1, {1}}}); });
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view group = argv[1];
    if (group == "stats") stats();
    else if (group == "filters") filters();
    else if (group == "bootstrap") bootstrap();
    else if (group == "ranks") ranks();
    else if (group == "regression") regression();
    else if (group == "runner") runner();
    else if (group == "json") json();
    else return 2;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
