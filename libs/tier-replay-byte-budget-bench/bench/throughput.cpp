#include "tier_replay/cache.hpp"
#include "tier_replay/report.hpp"
#include "tier_replay/workload.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace tier_replay;

namespace {
std::unique_ptr<Policy> make_policy(const std::string& name, std::uint64_t budget, const Trace& trace) {
    if (name == "LRU") return std::make_unique<LRU>(budget);
    if (name == "SLRU") return std::make_unique<SLRU>(budget);
    if (name == "ARC") return std::make_unique<ARC>(budget);
    if (name == "W-TinyLFU") return std::make_unique<WTinyLFU>(budget);
    return std::make_unique<BeladyMIN>(budget, trace, name == "Belady-MIN-byte-normalized" ? BeladyMode::ByteNormalized : BeladyMode::FarthestNextUse);
}
}

int main() {
    constexpr std::size_t events = 20'000;
    constexpr std::size_t items = 128;
    constexpr std::uint64_t budget = 64'000'000;
    const std::vector<std::string> policy_names{"LRU", "SLRU", "ARC", "W-TinyLFU", "Belady-MIN", "Belady-MIN-byte-normalized"};
    std::vector<SummaryRow> rows;
    std::cout << std::fixed << std::setprecision(3);
    for (const auto& workload : deterministic_workloads(events, items, 20261229)) {
        for (const auto& policy_name : policy_names) {
            auto policy = make_policy(policy_name, budget, workload.trace);
            const auto start = std::chrono::steady_clock::now();
            const auto result = replay(*policy, workload.trace);
            const auto stop = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(stop - start).count();
            const double throughput = seconds > 0.0 ? static_cast<double>(events) / seconds / 1e6 : 0.0;
            std::cout << workload.name << ',' << policy_name << ",throughput_mreps=" << throughput
                      << ",hit_rate=" << result.metrics.hit_rate() << ",byte_hit_rate=" << result.metrics.byte_hit_rate()
                      << ",fetched_bytes=" << result.metrics.fetched_bytes << '\n';
            rows.push_back({workload.name, policy_name, result.metrics});
        }
    }
    std::cout << "\n" << summary_markdown(rows) << '\n';
    return 0;
}
