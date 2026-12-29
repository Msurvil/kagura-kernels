#include "train_jsonl/trace.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t target = 64 * 1024 * 1024;
constexpr std::size_t chunk_size = 64 * 1024;
constexpr int repeats = 7;

struct Workload {
    std::string log;
    std::size_t cycles = 0;
};

Workload generate() {
    Workload workload;
    auto& log = workload.log;
    log.reserve(target + 1024 * 1024);
    std::uint32_t state = 17;
    while (log.size() < target) {
        const auto id = std::to_string(++workload.cycles);
        log += R"({"session_id":"stream-check","role":"user","content":"Check the offset of case )";
        log += id;
        log += R"( in the incremental reader. Run the tests and summarize the result."})" "\n";
        if (workload.cycles % 2) {
            log += R"({"role":"assistant","reasoning_content":"Exercise CRLF and split UTF-8 sequences first.","tool_calls":[{"id":"c)";
            log += id;
            log += R"(","type":"function","function":{"name":"shell","arguments":"{\"command\":\"test_reader --verbose\"}"}}]})" "\n";
        } else {
            log += R"({"type":"assistant","message":{"content":[{"type":"thinking","thinking":"Compare the offsets against the original file."},{"type":"tool_use","id":"c)";
            log += id;
            log += R"(","name":"shell","input":{"command":"test_reader --verbose","timeout":30}}]}})" "\n";
        }
        log += R"({"type":"tool_result","call_id":"c)";
        log += id;
        log += R"(","output":"Running reader checks...\n)";
        state = state * 1664525U + 1013904223U;
        const auto lines = workload.cycles % 128 == 0 ? 1850U : 2U + (state >> 26);
        for (unsigned i = 0; i < lines; ++i) {
            log += R"(  PASS tests/reader.cpp:)";
            log += std::to_string(i + 35);
            log += R"(  \"chunked read\" offset=)";
            log += std::to_string(i * 64);
            log += R"( bytes  \u2713\n)";
        }
        log += R"(Finished with exit code 0\n","is_error":false})" "\n";
        log += R"({"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"All checks passed. The byte offsets agree across chunk boundaries."}],"usage":{"input_tokens":512,"output_tokens":34}}})" "\n";
    }
    return workload;
}

train_jsonl::Summary run(train_jsonl::TraceParser& parser, std::string_view log,
                        std::vector<double>& latency) {
    parser.reset();
    while (!log.empty()) {
        const auto chunk = log.substr(0, chunk_size);
        const auto start = Clock::now();
        parser.feed(chunk);
        latency.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        log.remove_prefix(chunk.size());
    }
    return parser.finish().summary();
}
} // namespace

int main() {
    const auto data = generate();
    const auto n = data.cycles;
    train_jsonl::TraceParser parser;
    std::vector<double> latency;
    latency.reserve((data.log.size() / chunk_size + 1) * repeats);
    const auto expected = run(parser, data.log, latency);
    if (expected != train_jsonl::Summary{4 * n, 3 * n, n, n, n, 0, expected.total_chars,
                                        {512 * n, 34 * n, 546 * n}} || !expected.total_chars)
        throw std::runtime_error("unexpected synthetic trace");
    latency.clear();

    std::array<double, repeats> times{};
    for (auto& seconds : times) {
        const auto start = Clock::now();
        const auto result = run(parser, data.log, latency);
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (result != expected) throw std::runtime_error("summary changed during benchmark");
    }
    std::sort(times.begin(), times.end());
    std::sort(latency.begin(), latency.end());
    const double median = times[repeats / 2];

    std::cout << "bytes=" << data.log.size() << " lines=" << expected.records
              << " chars=" << expected.total_chars << " passes=" << repeats
              << " chunk_bytes=" << chunk_size << '\n'
              << std::fixed << std::setprecision(2)
              << "median_ms=" << 1000 * median
              << " MB/s=" << static_cast<double>(data.log.size()) / 1e6 / median
              << " lines/s=" << static_cast<double>(expected.records) / median
              << " chunk_p50_us=" << latency[latency.size() / 2]
              << " chunk_p95_us=" << latency[latency.size() * 95 / 100] << '\n';
}
