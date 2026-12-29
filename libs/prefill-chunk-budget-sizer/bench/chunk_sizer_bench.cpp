#include <prefill/chunk_budget_sizer.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <span>

namespace bench {

constexpr std::uint64_t kib = 1024;
constexpr std::uint64_t mib = 1024 * kib;
constexpr std::uint64_t gib = 1024 * mib;
constexpr prefill::Budget budget{24 * gib - 12 * gib, 512 * mib, 8 * gib, 8 * gib};
constexpr prefill::ChunkLimits limits{32, 16384, 32};
constexpr std::uint64_t longest = 128 * 1024;
std::uint64_t checksum = 0;

template<class Function>
double median_ns(std::size_t iterations, Function run) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 7> times{};
    for (auto& sample : times) {
        std::uint64_t sum = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            sum += run();
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
        sample = elapsed.count() / static_cast<double>(iterations);
        bench::checksum += sum;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void print_schedule(std::span<const std::uint64_t> chunks) {
    for (std::size_t i = 0; i < chunks.size();) {
        auto end = i + 1;
        while (end < chunks.size() && chunks[end] == chunks[i]) {
            ++end;
        }
        std::cout << (i == 0 ? "" : ",") << chunks[i];
        if (end - i > 1) {
            std::cout << 'x' << end - i;
        }
        i = end;
    }
}

bool measure(prefill::AttentionMode mode) {
    const bool flash = mode == prefill::AttentionMode::flash_tiled;
    const prefill::MemoryModel model{
        .fixed_bytes = 512 * mib,
        .hidden_bytes_per_token = 64 * kib,
        .qkv_bytes_per_token = 64 * kib,
        .mlp_act_bytes_per_token = 320 * kib,
        .moe_dispatch_bytes_per_token = 32 * kib,
        .logits_tail_bytes_per_token = 32 * kib,
        .attention = mode,
        .attention_bytes = flash ? 16 * kib : 64,
        .kv_page_tokens = 16,
        .kv_page_bytes = mib,
    };
    const prefill::ChunkBudgetSizer sizer(model, bench::limits);
    std::array<std::uint64_t, longest / limits.min_chunk> chunks{};
    std::cout << (flash ? "\nFlash tiled\n" : "\nMaterialized\n")
              << " tokens   ns/solve  Msolve/s     ns/plan  chunks  schedule (tokens x repetitions)\n";
    for (std::uint64_t prompt = 512; prompt <= longest; prompt *= 2) {
        const auto plan = sizer.plan(bench::budget, 0, prompt, chunks);
        if (plan.status != prefill::Status::ok || plan.chunk_count == 0 ||
            sizer.solve(bench::budget, 0, prompt).chunk_tokens != chunks.front()) {
            return false;
        }
        const auto schedule = std::span(chunks).first(plan.chunk_count);
        std::uint64_t sum = 0;
        for (const auto c : schedule) {
            sum += c;
        }
        if (sum != prompt) {
            return false;
        }
        const auto solve_ns = bench::median_ns(32768, [&] {
            return sizer.solve(bench::budget, 0, prompt).chunk_tokens;
        });
        const auto plan_ns = bench::median_ns(16384 / plan.chunk_count, [&] {
            const auto result = sizer.plan(bench::budget, 0, prompt, chunks);
            return result.planned_tokens + result.chunk_count + chunks.front();
        });
        std::cout << std::setw(7) << prompt << std::setw(11) << solve_ns
                  << std::setw(10) << 1000.0 / solve_ns << std::setw(12) << plan_ns
                  << std::setw(8) << plan.chunk_count << "  ";
        bench::print_schedule(schedule);
        std::cout << '\n';
    }
    return true;
}

} // namespace bench

int main() {
    std::cout << std::fixed << std::setprecision(1)
              << "24 GiB total, 12 GiB free, 512 MiB reserve, 8 GiB each for scratch and KV limits\n";
    if (!bench::measure(prefill::AttentionMode::flash_tiled) ||
        !bench::measure(prefill::AttentionMode::materialized)) {
        std::cerr << "Benchmark schedule validation failed\n";
        return 1;
    }
    std::cout << "Checksum " << bench::checksum << '\n';
}
