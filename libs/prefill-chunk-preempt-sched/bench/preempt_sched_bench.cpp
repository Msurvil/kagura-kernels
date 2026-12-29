#include "preempt_sched/simulator.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using preempt_sched::Policy;
using preempt_sched::Request;

std::vector<Request> mixed_workload() {
    std::vector<Request> requests;
    for (int i = 0; i < 8; ++i) {
        requests.push_back({0ms, 0, 256, 8ms, 8ms});
    }
    for (int i = 0; i < 4; ++i) {
        requests.push_back({i * 240ms, 16'384, 64, 900ms, 8ms});
    }
    for (int i = 0; i < 64; ++i) {
        requests.push_back({12ms + i * 24ms, 64, 32, 50ms, 8ms});
    }
    return requests;
}

double milliseconds(preempt_sched::Time time) {
    return std::chrono::duration<double, std::milli>(time).count();
}

} // namespace

int main() {
    const auto requests = mixed_workload();
    using Entry = std::pair<Policy, std::string_view>;
    constexpr std::array policies{
        Entry{Policy::PrefillFirst, "PrefillFirst"},
        Entry{Policy::DecodeFirstFixedChunk, "DecodeFirstFixedChunk"},
        Entry{Policy::AdaptiveDualSlo, "AdaptiveDualSlo"},
    };
    std::cout << "8 ready decoders, 4 x 16384 prompt tokens, 64 x 64 prompt tokens\n"
              << "Simulated time in ms, throughput includes prompt and output tokens\n"
              << std::left << std::setw(24) << "Policy" << std::right
              << std::setw(10) << "TTFT p50" << std::setw(10) << "TTFT p99"
              << std::setw(10) << "ITL p50" << std::setw(10) << "ITL p99"
              << std::setw(10) << "SLO %" << std::setw(12) << "tok/s"
              << std::setw(9) << "steps" << std::setw(10) << "met/total" << '\n';
    for (const auto& [policy, name] : policies) {
        const auto result = preempt_sched::simulate(requests, policy);
        const auto& m = result.metrics;
        if (m.total_tokens != 73'984) {
            std::cerr << "Incomplete workload\n";
            return 1;
        }
        std::cout << std::left << std::setw(24) << name << std::right
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << milliseconds(m.ttft_p50)
                  << std::setw(10) << milliseconds(m.ttft_p99)
                  << std::setw(10) << milliseconds(m.itl_p50)
                  << std::setw(10) << milliseconds(m.itl_p99)
                  << std::setw(10) << m.slo_attainment_percent
                  << std::setw(12) << m.tokens_per_second << std::setw(9) << m.steps
                  << std::setw(7) << m.requests_meeting_slos << '/' << requests.size() << '\n';
    }
}
