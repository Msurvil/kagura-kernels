// SPDX-License-Identifier: MIT
#include "weight_shard_planner/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
using namespace weight_shard_planner;
constexpr Bytes GiB = Bytes{1} << 30;
constexpr MemoryBudget budget{GiB / 2, GiB / 4, GiB / 4};
constexpr int iterations = 20'000;

double gib(Bytes bytes) { return static_cast<double>(bytes) / GiB; }

template<class T>
const T& checked(const Result<T>& result) {
    if (!result.ok()) {
        std::cerr << "Benchmark plan failed (" << result.message << ")\n";
        std::exit(1);
    }
    return result.value;
}

template<class F>
double measure(F run) {
    const auto expected = run();
    std::array<double, 5> times{};
    for (auto& time : times) {
        Bytes sum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            sum += run();
        }
        const auto end = std::chrono::steady_clock::now();
        if (sum != expected * iterations) {
            std::cerr << "Non-repeatable benchmark result\n";
            std::exit(1);
        }
        time = std::chrono::duration<double, std::micro>(end - start).count() / iterations;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void heading(std::string_view label, const ModelSpec& m) {
    std::cout << '\n' << label << "  |  " << m.weight_bpw << " bpw  |  "
              << gib(checked(model_footprint(m)).total_model_bytes) << " GiB weights\n";
    std::cout << "  GPU   VRAM   layers    weights       KV   reserve    used   experts\n";
}

void print_gpu(std::size_t id, const Device& d, const PipelineShard& s, ExpertRange experts = {}) {
    const Bytes weights = s.weight_bytes + experts.weight_bytes;
    std::cout << std::setw(5) << id << std::setw(7) << gib(d.vram_bytes)
              << std::setw(9) << s.layer_count << std::setw(11) << gib(weights)
              << std::setw(9) << gib(s.kv_bytes) << std::setw(10) << gib(s.reserved_bytes)
              << std::setw(8) << gib(weights + s.kv_bytes + s.reserved_bytes);
    if (experts.count) {
        std::cout << std::setw(10) << experts.count;
    }
    std::cout << '\n';
}

void latency(std::string_view solver, double us) {
    std::cout << "  " << solver << "  " << std::setprecision(3) << us
              << " us/plan" << std::setprecision(2);
}

void dense(std::string_view label, const ModelSpec& m, const DevicePool& pool) {
    const auto degree = static_cast<std::uint32_t>(pool.devices.size());
    const auto pipeline = [&] { return plan_pipeline_split(m, pool, budget); };
    const auto tensor = [&] { return plan_tensor_parallel(m, pool, degree, budget); };
    const auto pp = pipeline();
    const auto tp = tensor();
    heading(label, m);
    for (std::size_t i = 0; i < pool.devices.size(); ++i) {
        print_gpu(i, pool.devices[i], checked(pp).shards[i]);
    }
    const auto& rank = checked(tp);
    std::cout << "  TP" << degree << " per rank  " << gib(rank.weight_bytes_per_rank)
              << " GiB weights + " << gib(rank.kv_bytes_per_rank) << " GiB KV + "
              << gib(rank.reserved_bytes_per_rank) << " GiB reserve, "
              << rank.all_reduce_bytes_per_layer << " B sent/layer/token, "
              << rank.max_supported_context << " tokens max\n";
    latency("PP", measure([&] { return checked(pipeline()).shards.front().weight_bytes; }));
    latency("TP", measure([&] { return checked(tensor()).weight_bytes_per_rank; }));
    std::cout << '\n';
}

void sparse(std::string_view label, const ModelSpec& m, const DevicePool& pool) {
    MoeOptions options;
    options.vram_ceiling_bytes = 23 * GiB;
    options.nvme_bytes = 256 * GiB;
    // The hottest quarter accounts for 75% of expert selections.
    const auto hot = m.num_experts / 4;
    options.selection_probabilities.assign(m.num_experts, 0.25 * m.top_k / (m.num_experts - hot));
    std::fill_n(options.selection_probabilities.begin(), hot, 0.75 * m.top_k / hot);
    const auto tiers = [&] { return plan_moe_tier_split(m, pool, options, budget); };
    const auto result = tiers();
    const auto& plan = checked(result);
    heading(label, m);
    for (std::size_t i = 0; i < pool.devices.size(); ++i) {
        print_gpu(i, pool.devices[i], plan.gpus[i].backbone, plan.gpus[i].experts);
    }
    std::cout << "  Pinned host  " << gib(plan.host.weight_bytes) << " / " << gib(pool.host_ram_bytes)
              << " GiB (" << plan.host.count << " experts)    NVMe  " << gib(plan.nvme.weight_bytes)
              << " / " << gib(options.nvme_bytes) << " GiB (" << plan.nvme.count << " experts)\n";
    latency("EP", measure([&] { return checked(tiers()).nvme.weight_bytes; }));
    std::cout << "    Top-" << m.top_k << " bandwidth roofline  " << plan.tokens_per_second
              << " tokens/s\n";
}
}  // namespace

int main() {
    using namespace weight_shard_planner;
    const Device gpu{24 * GiB, 1000, 32};
    const ModelSpec dense7{32, 4096, 11008, 32, 32, 128, 32000, 1, 1, 16, 2, 8192, 128};
    const ModelSpec dense70{80, 8192, 28672, 64, 8, 128, 32000, 1, 1, 8, 2, 8192, 128};
    const ModelSpec moe120{39, 4096, 2048, 32, 8, 128, 65536, 120, 4, 4.5, 2, 8192, 128};
    const ModelSpec moe671{57, 7168, 2048, 56, 8, 128, 128000, 264, 8, 4.5, 2, 8192, 128};
    std::cout << std::fixed << std::setprecision(2)
              << "weight-shard-planner  |  GiB  |  8192 tokens  |  1 GiB reserved per active GPU\n"
              << "Median of 5 x " << iterations << " plans  |  MoE ceiling 23 GiB/GPU\n";
    dense("Dense 7B  /  PP", dense7, {{gpu, {16 * GiB, 700, 24}}});
    dense("Dense 70B /  PP", dense70, {std::vector<Device>(4, gpu)});
    dense("Dense 70B /  PP", dense70, {{{96 * GiB, 3000, 64}}});
    sparse("MoE 120B  /  EP", moe120, {{gpu, gpu}, 16 * GiB});
    sparse("MoE 671B  /  EP", moe671, {std::vector<Device>(4, gpu), 128 * GiB});
}
