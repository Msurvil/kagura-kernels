#include "check.hpp"
#include "parser.hpp"
#include "prom_metrics/registry.hpp"

int main() {
    const std::string header = "# HELP a Docs\n# TYPE a gauge\n";
    for (const auto& line : {"a{x=\"bad\\t\"} 1\n", "a{x=\"oops} 1\n", "a{x=\"q\",x=\"r\"} 1\n",
                             "a{x=\"hello\nworld\"} 1\n", "a{x=\"q\",} 1\n", "a{1x=\"v\"} 1\n",
                             "a 12junk\n", "a 1.2.3\n", "a 1", "a 1\na 2\n", "b 1\n", "a \n",
                             "a{__id=\"v\"} 2\n", "a 1\n# EOF\n"}) {
        test::rejects([&] { test::parse(header + line); });
    }
    test::rejects([&] { test::parse(header + "a 0\n", true); });
    test::rejects([&] { test::parse("a 1\n"); });
    test::rejects([&] { test::parse("# HELP x Bad\\q\n# TYPE x counter\nx 0\n"); });
    test::rejects([&] { test::parse("# HELP x Calls\n# TYPE x counter\nx -1\n"); });
    test::rejects([&] { test::parse("# HELP x Calls\n# TYPE x counter\nx 1\n# EOF\n", true); });
    test::rejects([&] { test::parse("# HELP x Calls\n# TYPE y counter\nx 1\n"); });
    test::rejects([&] { test::parse("# HELP x Calls\n# TYPE x other\nx 1\n"); });
    test::rejects([&] { test::parse(header + "a 1\n" + header + "a 2\n"); });

    const std::string prefix = "# HELP h Time\n# TYPE h histogram\n";
    const std::string bins = "h_bucket{le=\"1\"} 1\nh_bucket{le=\"2\"} 3\n";
    const std::string infinity = "h_bucket{le=\"+Inf\"} 4\n";
    const std::string end = "h_sum 7\nh_count 4\n";
    test::check(test::parse(prefix + bins + infinity + end).size() == 1);
    test::rejects([&] { test::parse(prefix + bins + end); });
    test::rejects([&] { test::parse(prefix + bins + infinity); });
    test::rejects([&] { test::parse(prefix + bins + "h_bucket{le=\"+Inf\"} 2\n" + end); });
    test::rejects([&] { test::parse(prefix + bins + "h_bucket{le=\"1\"} 4\n" + infinity + end); });
    test::rejects([&] { test::parse(prefix + bins + infinity + "h_sum 7\nh_count 5\n"); });
    test::rejects([&] { test::parse(prefix + bins + infinity + "h_sum{id=\"q\"} 7\nh_count 4\n"); });
    test::rejects([&] { test::parse(prefix + bins + infinity + "h_sum 7\nh_count 4.0\n"); });

    // Round-trip every permitted escape adjacent to delimiters and multibyte characters.
    prom_metrics::Registry registry;
    const std::string utf8 = "\xc3\xb1\xe2\x82\xac\xf0\x9f\x8c\x8d";
    const std::string value = utf8 + "{},= \n\"\\\n\\\"";
    registry.add_histogram("h", utf8, {}, {{"m", value}}).observe(5);
    std::string text;
    registry.render_prometheus(text);
    const auto parsed = test::parse(text);
    test::check(parsed.front().help == utf8);
    test::check(parsed.front().samples.size() == 3);
    for (const auto& sample : parsed.front().samples) {
        test::check(sample.labels.at("m") == value);
    }
}
