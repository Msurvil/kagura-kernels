#include "check.hpp"
#include "parser.hpp"
#include "prom_metrics/inference.hpp"

int main() {
    using namespace std::chrono_literals;
    using namespace prom_metrics;
    Registry registry;
    test::rejects([&] { InferenceMetrics invalid(registry, {}, 0); });
    test::rejects([&] { InferenceMetrics invalid(registry, {}, 8, 0s); });
    test::rejects([&] { InferenceMetrics invalid(registry, {{"le", "x"}}); });
    std::string output;
    registry.render_prometheus(output);
    test::check(output.empty());
    InferenceMetrics a(registry, {{"model", "a"}}, 2, 1s);
    InferenceMetrics b(registry, {{"model", "b"}}, 2, 1s);
    const auto time = RecentRing::Clock::time_point{};
    a.requests.inc(3);
    a.active_requests.add(3);
    a.active_requests.add(-1);
    a.queue_depth.set(1);
    a.kv_hit_ratio.set(0.75);
    a.vram_bytes.set(65536);
    test::check(!a.tpot.observe(-1us, time));
    test::check(a.ttft.observe(10ms, time));
    test::check(a.ttft.observe(20ms, time));
    test::check(a.ttft.observe(75ms, time));
    test::check(a.tpot.observe(3us, time));
    test::check(a.tpot.observe(5us, time));
    b.requests.inc();
    test::check(b.ttft.observe(7s, time));

    const auto recent = a.ttft.recent.summary(time);
    test::check(!recent.complete && recent.count == 2 && recent.p99 == 75000);
    test::check(a.tpot.recent.summary(time).p50 == 3);
    test::check(a.ttft.recent.summary(time + 1s).count == 0);

    registry.render_prometheus(output);
    const auto metrics = test::parse(output);
    test::check(metrics.size() == 7);
    for (const auto& family : metrics) {
        test::check(family.samples.front().labels.at("model") == "a");
        test::check(family.samples.back().labels.at("model") == "b");
    }
    test::check(metrics[0].name == "llm_active_requests" && metrics[0].samples[0].value == "2");
    test::check(metrics[1].name == "llm_kv_hit_ratio" && metrics[1].samples[0].value == "0.75");
    test::check(metrics[2].name == "llm_queue_depth" && metrics[2].samples[0].value == "1");
    test::check(metrics[3].name == "llm_requests_total" && metrics[3].samples[0].value == "3");
    test::check(metrics[4].name == "llm_tpot_seconds" && metrics[4].samples[12].value == "0.000008");
    test::check(metrics[5].name == "llm_ttft_seconds" && metrics[5].samples[12].value == "0.105");
    test::check(metrics[5].samples[13].value == "3" && metrics[5].samples[24].value == "0");
    test::check(metrics[5].samples[25].value == "1");
    test::check(metrics[6].name == "llm_vram_bytes" && metrics[6].samples[0].value == "65536");
    registry.render_prometheus(output, Format::open_metrics);
    test::check(test::parse(output, true).size() == 7);
}
