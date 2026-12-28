// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace moe_cache;
using Index = std::size_t;

struct Options {
    Shape shape;
    Hardware hw;
    Budget total{1800, 7800};
    Count seed{2026};
    Index train{128}, rounds{256}, depth{2};
    std::string output{"results"};
};

template<class T>
void parse_number(std::string_view value, T& dest) {
    const auto end = value.data() + value.size();
    const auto [last, error] = std::from_chars(value.data(), end, dest);
    if (error != std::errc{} || last != end) throw std::invalid_argument("invalid numeric argument");
}

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string_view key(argv[i]), value(argv[i + 1]);
        if (key == "--train") parse_number(value, opt.train);
        else if (key == "--rounds") parse_number(value, opt.rounds);
        else if (key == "--seed") parse_number(value, opt.seed);
        else if (key == "--depth") parse_number(value, opt.depth);
        else if (key == "--layers") parse_number(value, opt.shape.layers);
        else if (key == "--experts") parse_number(value, opt.shape.experts);
        else if (key == "--top-k") parse_number(value, opt.shape.top_k);
        else if (key == "--batch") parse_number(value, opt.shape.batch);
        else if (key == "--vram") parse_number(value, opt.total.vram);
        else if (key == "--ram") parse_number(value, opt.total.ram);
        else if (key == "--vram-gbs") parse_number(value, opt.hw.vram_gbs);
        else if (key == "--tflops") parse_number(value, opt.hw.tflops);
        else if (key == "--h2d-gbs") parse_number(value, opt.hw.h2d_gbs);
        else if (key == "--nvme-gbs") parse_number(value, opt.hw.nvme_gbs);
        else if (key == "--overlap") parse_number(value, opt.hw.overlap);
        else if (key == "--expert-mib") parse_number(value, opt.hw.expert_mib);
        else if (key == "--output") opt.output = value;
        else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (opt.rounds == 0 || opt.train > std::numeric_limits<Index>::max() - opt.rounds ||
        opt.output.empty() || opt.shape.top_k == 0 || opt.shape.top_k > opt.shape.experts ||
        opt.shape.batch < 1 || opt.shape.batch > 5) {
        throw std::invalid_argument("invalid run dimensions");
    }
    opt.hw.validate();
    return opt;
}

double percent(Count part, Count total) {
    return total ? 100.0 * static_cast<double>(part) / static_cast<double>(total) : 0.0;
}

void write_row(std::ostream& csv, std::ostream& md, Workload workload, Policy policy,
               bool optimized, bool enabled, const Metrics& m, const Hardware& hw,
               double baseline, double no_prefetch) {
    const auto time = m.ms_per_round();
    const auto speedup = baseline / time;
    const auto h2d = m.h2d_gib_per_round(hw);
    const auto config = optimized ? "optimized" : "uniform";
    const auto pf = enabled ? "on" : "off";
    const auto hot = percent(m.vram, m.requests()), warm = percent(m.ram, m.requests());
    const auto cold = percent(m.nvme, m.requests());
    const auto useful = percent(m.useful, m.issued);
    const auto waste = percent(m.issued - m.useful, m.issued);
    const auto hidden = m.hidden_ms / static_cast<double>(m.rounds);
    csv << name(workload) << ',' << name(policy) << ',' << config << ',' << pf << ','
        << hot << ',' << warm << ',' << cold << ',' << h2d << ',' << time << ',' << speedup << ','
        << useful << ',' << waste << ',' << hidden << ',' << no_prefetch - time << ','
        << m.rounds << ',' << m.vram << ',' << m.ram << ',' << m.nvme << ',' << m.h2d() << ','
        << m.issued << ',' << m.useful << ',' << m.extra_disk << ',' << m.disk_reads() << '\n';
    md << "| " << name(policy) << " | " << config << " | " << pf << " | " << hot << " | "
       << warm << " | " << cold << " | " << h2d << " | " << time << " | " << speedup
       << " | " << useful << " | " << waste << " | " << hidden << " | " << no_prefetch - time << " |\n";
}

void run(const Options& opt) {
    const auto& hw = opt.hw;
    const auto& s = opt.shape;
    const auto equal = uniform(s.layers, s.experts, opt.total);
    std::ofstream csv, md, budgets;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    md.exceptions(std::ios::failbit | std::ios::badbit);
    budgets.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(opt.output + ".csv", std::ios::binary);
    md.open(opt.output + ".md", std::ios::binary);
    budgets.open(opt.output + ".budgets.csv", std::ios::binary);
    budgets << "workload,layer,uniform_vram,uniform_ram,optimized_vram,optimized_ram\n";
    csv << std::fixed << std::setprecision(8)
        << "workload,policy,allocation,prefetch,t0_pct,t1_pct,t2_pct,h2d_gib_round,ms_round,"
           "speedup,pf_hit_pct,pf_redundant_pct,hidden_ms_round,net_saved_ms_round,rounds,"
           "vram_hits,ram_hits,demand_disk_reads,h2d_copies,pf_issued,pf_useful,extra_disk_reads,disk_reads\n";
    md << "# moe-tier-cache-sim\n\n"
       << "Seed " << opt.seed << ", " << opt.train << " training and " << opt.rounds
       << " measured rounds from cold. " << s.layers << " layers x " << s.experts
       << " experts, top-k " << s.top_k << ", M " << s.batch << " (burst uses 5/1). "
       << opt.total.vram << " VRAM and " << opt.total.ram << " RAM slots, depth " << opt.depth << ".\n\n"
       << hw.expert_mib << " MiB/expert, " << hw.tflops << " TFLOP/s, VRAM/H2D/NVMe "
       << hw.vram_gbs << '/' << hw.h2d_gbs << '/' << hw.nvme_gbs << " GB/s, overlap " << hw.overlap
       << ". All times are modeled ms/round. Speedup uses uniform LRU without prefetch within each workload. "
          "Tier shares count deduplicated demand before staging. PF hit and waste are zero when idle. "
          "Net savings compare against the same policy and allocation with PF off.\n"
       << std::fixed << std::setprecision(3);

    for (auto workload : workloads) {
        const auto trace = generate(workload, s, opt.train + opt.rounds, opt.seed);
        const auto freq = histogram(trace, opt.train);
        const auto tuned = optimize(freq, opt.total);
        for (Index l = 0; l < s.layers; ++l) {
            budgets << name(workload) << ',' << l << ',' << equal[l].vram << ',' << equal[l].ram
                    << ',' << tuned[l].vram << ',' << tuned[l].ram << '\n';
        }
        Markov predictor(trace, opt.train);
        md << "\n## " << name(workload) << "\n\n"
           << "| Policy | Slots | PF | T0 % | T1 % | T2 % | H2D GiB/round | ms/round | Speedup | "
              "PF hit % | Waste % | Hidden ms | Net ms |\n"
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
        double baseline = 0;
        for (auto policy : policies) {
            for (bool optimized : {false, true}) {
                const auto& slots = optimized ? tuned : equal;
                double no_prefetch = 0;
                for (bool enabled : {false, true}) {
                    const auto m = simulate(trace, opt.train, slots, policy, freq, hw,
                                            enabled ? &predictor : nullptr, opt.depth);
                    if (!enabled) no_prefetch = m.ms_per_round();
                    if (!enabled && !optimized && policy == Policy::lru) baseline = no_prefetch;
                    write_row(csv, md, workload, policy, optimized, enabled, m, hw, baseline, no_prefetch);
                }
            }
        }
        std::cout << name(workload) << " 20 configurations, baseline " << baseline << " ms/round\n";
    }
    csv.close();
    md.close();
    budgets.close();
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "cache_bench [--output PREFIX] [--seed N] [--train N] [--rounds N]\n"
                     "  [--layers N] [--experts N] [--top-k N] [--batch 1..5] [--depth N]\n"
                     "  [--vram SLOTS] [--ram SLOTS] [--expert-mib SIZE] [--tflops RATE]\n"
                     "  [--vram-gbs RATE] [--h2d-gbs RATE] [--nvme-gbs RATE] [--overlap 0..1]\n";
        return 0;
    }
    try {
        run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "cache_bench: " << error.what() << '\n';
        return 1;
    }
}
