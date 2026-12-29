#include <train_trace/verifier.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace train_trace;
using Clock = std::chrono::steady_clock;
constexpr std::size_t trace_count = 65536;
constexpr std::size_t passes = 7;

constexpr Field search_fields[]{{"term", Type::string}, {"page", Type::integer}};
constexpr Field details_fields[]{{"ids", Type::array}, {"full", Type::boolean}};
constexpr Field filter_fields[]{{"config", Type::object}};
constexpr ToolSchema tools[]{
    {"search", search_fields, false},
    {"details", details_fields, false},
    {"filter", filter_fields, false}
};
constexpr Options options{tools, true};

struct Record {
    std::string query;
    std::array<Step, 12> steps;

    std::size_t prepare(std::size_t index) {
        const auto t = static_cast<std::int64_t>(index * 16);
        query = "{\"term\":\"route " + std::to_string(index) + "\",\"page\":1}";
        const bool reverse = index % 2 != 0;
        steps = {{
            {Role::user, 0, t, "Find the route and check available connections."},
            Step::call(1, t + 1, "a", "search", query),
            Step::call(2, t + 1, "b", "details", R"({"ids":[3,5,8],"full":true})"),
            Step::result(3, t + 2, reverse ? "b" : "a", "three matches"),
            Step::result(4, t + 3, reverse ? "a" : "b", "two connections"),
            Step::call(5, t + 4, "c", "filter", R"({"config":{"limit":1,"open":true}})"),
            Step::result(6, t + 5, "c", "one connection"),
            {Role::assistant, 7, t + 6, "One route is available."},
            {Role::user, 8, t + 7, "Show details for the first stop."},
            Step::call(9, t + 8, "d", "details", R"({"ids":[3],"full":false})"),
            Step::result(10, t + 9, "d", "stop 3 is open"),
            {Role::assistant, 11, t + 10, "The first stop is open."}
        }};
        std::size_t bytes = 0;
        for (const auto& step : steps)
            bytes += step.text.size() + step.id.size() + step.tool.size() + step.arguments.size();
        return bytes;
    }
};

DatasetHealth run(const std::vector<Record>& corpus) {
    DatasetHealth health;
    for (const auto& record : corpus) health.add(verify(record.steps, options));
    return health;
}

} // namespace

int main() {
    std::vector<Record> corpus(trace_count);
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < corpus.size(); ++i) bytes += corpus[i].prepare(i);
    if (run(corpus).accepted != trace_count) return 1;

    std::array<double, passes> elapsed{};
    for (double& seconds : elapsed) {
        const auto start = Clock::now();
        const auto health = run(corpus);
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (seconds <= 0 || health.accepted != trace_count ||
            health.kept_steps != trace_count * corpus.front().steps.size()) return 1;
    }
    std::sort(elapsed.begin(), elapsed.end());
    const auto median = elapsed[passes / 2];
    std::printf("traces/pass=%zu steps/trace=%zu payload_bytes/pass=%zu timed_passes=%zu\n",
                trace_count, corpus.front().steps.size(), bytes, passes);
    std::printf("median=%.6f s  %.0f traces/sec  %.2f MB/s  %.1f ns/trace\n",
                median, trace_count / median, static_cast<double>(bytes) / 1e6 / median,
                1e9 * median / trace_count);
}
