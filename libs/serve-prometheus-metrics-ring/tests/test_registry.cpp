#include "check.hpp"
#include "prom_metrics/registry.hpp"

int main() {
    using namespace prom_metrics;
    Registry registry;
    std::string out("stale");
    registry.render_prometheus(out);
    test::check(out.empty());
    registry.render_prometheus(out, Format::open_metrics);
    test::check(out == "# EOF\n");

    for (const auto& name : {"", "0bytes", "bad-name", "bad name", "bad\nname", "a{"}) {
        test::rejects([&] { registry.add_counter(name, "docs"); });
    }
    test::rejects([&] { registry.add_counter("_total", "docs"); });
    for (const auto& name : {"", "0x", "__name__", "a:b", "a-b", "x=", "x\""}) {
        test::rejects([&] { registry.add_gauge("x", "docs", {{name, "abc"}}); });
    }
    for (const std::string invalid : {"\x80", "\xc0\x80", "\xe0\x80\x80", "\xed\xa0\x80",
                                      "\xf0\x81\x80\x80", "\xf4\x90\x80\x80", "\xe2\x82",
                                      "\xc3q", "\xf5\x80\x80\x80"}) {
        test::rejects([&] { registry.add_gauge("x", invalid); });
        test::rejects([&] { registry.add_gauge("x", "docs", {{"value", invalid}}); });
    }
    test::rejects([&] { registry.add_gauge("x", "docs", {{"a", "1"}, {"a", "2"}}); });
    test::rejects([&] { registry.add_histogram("x", "docs", {1}, {{"le", "2"}}); });
    test::rejects([&] { registry.add_histogram("x", "docs", {1, 0}); });
    test::rejects([&] { registry.add_histogram("x", "docs", {}, {}, static_cast<Scale>(7)); });
    registry.render_prometheus(out);
    test::check(out.empty());

    auto& handle = registry.add_counter("serve:requests", "Calls", {{"b", "2"}, {"a", "1"}});
    registry.add_counter("serve:requests_total", "Calls", {{"a", "3"}, {"b", "4"}});
    test::rejects([&] { registry.add_counter("serve:requests", "Calls", {{"a", "1"}, {"b", "2"}}); });
    test::rejects([&] { registry.add_counter("serve:requests", "Calls", {{"id", "1"}}); });
    test::rejects([&] { registry.add_counter("serve:requests", "Wrong", {{"a", "5"}, {"b", "6"}}); });
    test::rejects([&] { registry.add_gauge("serve:requests", "Calls"); });
    test::rejects([&] { registry.add_gauge("serve:requests_total", "Calls"); });
    test::rejects([&] { registry.add_gauge("serve:requests_created", "Calls"); });

    registry.add_histogram("time", "Timing", {1, 5}, {{"host", "1"}});
    test::rejects([&] { registry.add_histogram("time", "Timing", {1}, {{"host", "2"}}); });
    test::rejects([&] {
        registry.add_histogram("time", "Timing", {1, 5}, {{"host", "2"}}, Scale::micro);
    });
    for (const auto& suffix : {"_count", "_bucket", "_sum", "_created"}) {
        test::rejects([&] { registry.add_gauge(std::string("time") + suffix, "Other"); });
    }
    registry.add_gauge("latency_sum", "Existing");
    test::rejects([&] { registry.add_histogram("latency", "Timing", {1}); });
    handle.inc(7);
    registry.render_prometheus(out);
    test::check(out.find("serve:requests_total{a=\"1\",b=\"2\"} 7\n") != std::string::npos);
}
