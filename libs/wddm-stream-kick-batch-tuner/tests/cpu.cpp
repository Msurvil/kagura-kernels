#include "wddm/simulator.hpp"
#include "wddm/workload.hpp"

#include <iostream>
#include <limits>
#include <string_view>

using namespace wddm;

namespace {

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(#__VA_ARGS__); } while (false)

template<class Error, class Function>
void expect_error(Function call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

constexpr Plan query{Mode::query, 2};
constexpr Plan graph{Mode::graph, 2};
constexpr Model small{
    .launch_ns = 3, .query_ns = 2, .graph_launch_ns = 4, .graph_node_ns = 1,
    .dispatch_ns = 2, .transit_ns = 1, .buffer_capacity = 0, .timeout_ns = 0,
    .record_ns = 2, .visibility_ns = 1, .poll_ns = 2, .poll_pause_ns = 1
};
constexpr std::array<Nanoseconds, 3> example{1, 2, 5};

void batching() {
    static_assert(plans.size() == 12);
    static_assert(query.batch_size(1) == 1 && graph.batch_size(0) == 0);
    std::array<Nanoseconds, layer_count> work{};
    std::array<KernelEvent, layer_count> events{};
    for (auto plan : plans) {
        const auto s = simulate(plan, small, work, events);
        CHECK(s.batches == (layer_count + plan.interval - 1) / plan.interval);
        CHECK(s.batches == s.dispatches);
        for (std::size_t i = 1; i < layer_count; ++i) {
            CHECK((events[i].release_ns != events[i - 1].release_ns) == (i % plan.interval == 0));
        }
        CHECK(s.time.submit_ns == events.back().release_ns);
        CHECK(s.time.gpu.busy_ns == 0);
        CHECK(s.time.gpu.idle_ns == s.last_finish_ns - s.first_start_ns);
        CHECK(simulate(plan, small, work) == s);
    }
}

void query_timeline() {
    std::array<KernelEvent, 3> events{};
    const auto s = simulate(query, small, example, events);
    CHECK(events[0] == KernelEvent{8, 11, 11, 12});
    CHECK(events[1] == KernelEvent{8, 11, 12, 14});
    CHECK(events[2] == KernelEvent{13, 16, 16, 21});
    CHECK(s.first_start_ns == 11 && s.last_finish_ns == 21);
    CHECK(s.time == Measurement{13, 23, 8, 3, {8, 2, 2}});
}

void graph_timeline() {
    std::array<KernelEvent, 3> events{};
    auto m = small;
    m.buffer_capacity = 1;
    m.timeout_ns = 1;
    const auto s = simulate(graph, m, example, events);
    CHECK(events[0] == KernelEvent{6, 9, 9, 10});
    CHECK(events[1] == KernelEvent{6, 9, 10, 12});
    CHECK(events[2] == KernelEvent{11, 14, 14, 19});
    CHECK(s.time == Measurement{11, 21, 8, 3, {8, 2, 2}});
    CHECK(s.batches == 2 && s.dispatches == 2);
}

void auto_flush() {
    std::array<KernelEvent, 3> events{};
    auto m = small;
    m.timeout_ns = 3;
    const auto s = simulate({Mode::query, 4}, m, example, events);
    CHECK(s.batches == 1 && s.dispatches == 3);
    CHECK(events[0].release_ns == 6 && events[1].release_ns == 9 && events[2].release_ns == 11);
    m.buffer_capacity = 2;
    m.timeout_ns = 0;
    const auto t = simulate({Mode::query, 4}, m, example, events);
    CHECK(t.batches == 1 && t.dispatches == 2);
    CHECK(events[0].release_ns == 6 && events[1].release_ns == 6 && events[2].release_ns == 11);
    m.buffer_capacity = 0;
    m.timeout_ns = 1;
    const auto u = simulate(query, m, example, events);
    CHECK(u.dispatches == 3 && u.time.submit_ns == 13);
    CHECK(events[2].release_ns == 12);
}

void overlap() {
    auto m = small;
    m.dispatch_ns = 10;
    std::array<KernelEvent, 3> events{};
    const std::array<Nanoseconds, 3> work{25, 7, 2};
    const auto s = simulate({Mode::query, 1}, m, work, events);
    CHECK(events[0] == KernelEvent{5, 16, 16, 41});
    CHECK(events[1] == KernelEvent{10, 26, 41, 48});
    CHECK(events[2] == KernelEvent{15, 36, 48, 50});
    CHECK(s.time.gpu == GpuTimes{34, 0, 0});
}

void polling() {
    auto m = small;
    m.visibility_ns = 2;
    const auto exact = simulate(query, m, example);
    CHECK(exact.time.wall_ns == 23 && exact.time.polls == 3);
    ++m.visibility_ns;
    const auto missed = simulate(query, m, example);
    CHECK(missed.time.wall_ns == 26 && missed.time.polls == 4);
    m.visibility_ns = 0;
    m.record_ns = 100;
    CHECK(simulate(query, m, example).time.polls == 1);
    m.poll_ns = 1;
    m.poll_pause_ns = 0;
    m.visibility_ns = 1'000'000'000'000ULL;
    CHECK(simulate(query, m, example).time.polls == m.visibility_ns);
}

void validation() {
    CHECK(simulate(query, {}, {}) == Simulation{});
    std::array<KernelEvent, 2> short_trace{};
    expect_error<std::invalid_argument>([&] { (void)simulate(query, {}, example, short_trace); });
    auto m = small;
    m.poll_ns = 0;
    expect_error<std::invalid_argument>([&] { (void)simulate(graph, m, example); });
    Tuner tuner;
    for (Plan plan : {Plan{Mode::graph, 0}, Plan{Mode::query, 3}, Plan{static_cast<Mode>(42), 1}}) {
        CHECK(!plan.valid());
        expect_error<std::invalid_argument>([&] { (void)plan.batch_size(40); });
        expect_error<std::invalid_argument>([&] { (void)simulate(plan, {}, example); });
        expect_error<std::invalid_argument>([&] { tuner.observe(plan, 1); });
    }
    expect_error<std::invalid_argument>([&] { (void)tuner.best(static_cast<Mode>(42)); });
}

void overflow() {
    constexpr auto max = std::numeric_limits<Nanoseconds>::max();
    auto m = small;
    m.launch_ns = max;
    expect_error<std::overflow_error>([&] { (void)simulate(query, m, example); });
    m = small;
    m.graph_node_ns = max;
    expect_error<std::overflow_error>([&] { (void)simulate(graph, m, example); });
    m = small;
    m.poll_pause_ns = max;
    expect_error<std::overflow_error>([&] { (void)simulate(graph, m, example); });
    m = small;
    const std::array<Nanoseconds, 1> huge{max};
    expect_error<std::overflow_error>([&] { (void)simulate(query, m, huge); });
    m.timeout_ns = max;
    CHECK(simulate(query, m, example) == simulate(query, small, example));
    m.poll_ns = 1;
    m.poll_pause_ns = 0;
    m.visibility_ns = max - 21;
    CHECK(simulate(query, m, example).time.wall_ns == max);
    ++m.visibility_ns;
    expect_error<std::overflow_error>([&] { (void)simulate(query, m, example); });
}

void recommendation() {
    Tuner tuner;
    CHECK(!tuner.best());
    for (auto plan : plans) {
        if (plan.mode == Mode::query) tuner.observe(plan, 60);
    }
    CHECK(tuner.best(Mode::query)->plan == plans.front());
    CHECK(!tuner.best());
    for (auto plan : plans) {
        if (plan.mode == Mode::graph) tuner.observe(plan, 100);
    }
    tuner.observe(graph, 0);
    CHECK(tuner.best()->plan == plans.front());
    tuner.observe(graph, 50);
    CHECK(tuner.best()->plan == graph && tuner.best()->median_wall_ns == 50);
    tuner.observe(graph, 1'000'000);
    CHECK(tuner.best()->plan == plans.front()); // Upper median of 0,50,100,1000000.
    for (std::size_t i = 0; i < Tuner::window; ++i) tuner.observe(graph, 40);
    tuner.observe(graph, 1'000'000);
    CHECK(tuner.best()->plan == graph && tuner.best()->median_wall_ns == 40);
}

void sweep() {
    const auto tune = [](Nanoseconds duration) {
        Tuner tuner;
        std::array<Nanoseconds, layer_count> work{};
        work.fill(duration);
        for (auto p : plans) tuner.observe(p, simulate(p, {}, work).time.wall_ns);
        return tuner;
    };
    const auto medium = tune(2'500);
    CHECK(medium.best(Mode::query)->plan == Plan{Mode::query, 4});
    CHECK(medium.best(Mode::query)->median_wall_ns == 114'400);
    CHECK(medium.best()->plan == graph && medium.best()->median_wall_ns == 108'800);
    CHECK(tune(100).best()->plan == Plan{Mode::graph, 32});
    CHECK(tune(100'000).best()->plan == Plan{Mode::graph, 1});
}

void adaptation() {
    Tuner tuner;
    for (std::size_t i = 0; i < Tuner::warmup; ++i) {
        for (auto candidate : plans) {
            CHECK(tuner.next() == candidate);
            tuner.observe(candidate, candidate == query ? 10 : 100);
        }
    }
    for (std::size_t i = 0; i < Tuner::probe_period * plans.size() * Tuner::window; ++i) {
        const auto p = tuner.next();
        if ((i + 1) % Tuner::probe_period == 0)
            CHECK(p == plans[(i / Tuner::probe_period) % plans.size()]);
        else
            CHECK(p == tuner.best()->plan);
        tuner.observe(p, p == graph ? 5 : 100);
    }
    CHECK(tuner.best()->plan == graph);
}

void block_timing() {
    std::array<BlockTimes, 6> stamps{{
        {105, 110}, {100, 108}, {116, 121}, {115, 122}, {125, 130}, {127, 131}
    }};
    CHECK(summarize_blocks(stamps, 2) == GpuTimes{23, 8, 5});
    CHECK(summarize_blocks({}, 1) == GpuTimes{});
    expect_error<std::invalid_argument>([&] { (void)summarize_blocks(stamps, 0); });
    expect_error<std::invalid_argument>([&] { (void)summarize_blocks(stamps, 4); });
    stamps[2].begin = 109;
    expect_error<std::invalid_argument>([&] { (void)summarize_blocks(stamps, 2); });
    stamps[2].begin = 122;
    expect_error<std::invalid_argument>([&] { (void)summarize_blocks(stamps, 2); });
    const auto maximum = std::numeric_limits<Nanoseconds>::max();
    const std::array<BlockTimes, 2> boundary{{{0, 0}, {0, maximum}}};
    CHECK(summarize_blocks(boundary, 1) == GpuTimes{maximum, 0, 0});
}

void oracle() {
    static_assert(std::bit_cast<std::uint32_t>(input_value(0)) == 0x3f800000u);
    static_assert(layer_bias(39) == 1600.0f / 4096.0f);
    std::array<float, 257> data{};
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = input_value(i);
    const auto before = data;
    reference(data, 0);
    CHECK(data == before);
    reference(data);
    for (std::size_t i = 0; i < data.size(); ++i) CHECK(data[i] == before[i] + 820.0f / 4096.0f);
    reference_layer(data, 1.0f);
    CHECK(data.front() == -820.0f / 4096.0f);
    reference({});
}

} // namespace

void tick_parity();

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    const struct Test { std::string_view name; void (*run)(); } tests[] = {
        {"batching", batching}, {"query_timeline", query_timeline},
        {"graph_timeline", graph_timeline}, {"auto_flush", auto_flush},
        {"overlap", overlap}, {"polling", polling}, {"validation", validation},
        {"overflow", overflow}, {"recommendation", recommendation},
        {"adaptation", adaptation}, {"oracle", oracle}, {"tick_parity", tick_parity},
        {"block_timing", block_timing}, {"sweep", sweep}
    };
    for (const auto& test : tests) {
        if (test.name == name) {
            test.run();
            return 0;
        }
    }
    throw std::invalid_argument("unknown test");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
