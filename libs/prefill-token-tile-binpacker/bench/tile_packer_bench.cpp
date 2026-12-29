#include "prefill/tile_bin_packer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

constexpr std::size_t experts = 128;
constexpr unsigned top_k = 6;
constexpr unsigned lanes = 32;
constexpr unsigned cutoff = 4;
constexpr unsigned max_tokens = 4096;
constexpr unsigned layer_count = 32;
constexpr unsigned repetitions = 128;
constexpr unsigned samples = 9;
using Counts = std::array<std::uint32_t, experts>;
using Layers = std::array<Counts, layer_count>;

// Integer rank weights and a fixed engine keep the route stream reproducible.
Layers make_layers(unsigned tokens) {
    std::mt19937 random(1729u + tokens);
    Counts cdf{};
    std::uint32_t total = 0;
    for (std::uint32_t rank = 1; rank <= experts; ++rank) {
        total += 1000000u / rank;
        cdf[rank - 1] = total;
    }
    Layers layers{};
    for (auto& layer : layers) {
        std::array<unsigned, experts> visited{};
        for (unsigned t = 1; t <= tokens; ++t) {
            for (unsigned k = 0; k < top_k;) {
                const auto draw = (static_cast<std::uint64_t>(random()) * total) >> 32;
                const auto it = std::upper_bound(cdf.begin(), cdf.end(), draw);
                const auto id = static_cast<std::size_t>(it - cdf.begin());
                if (visited[id] != t) {
                    visited[id] = t;
                    ++layer[id];
                    ++k;
                }
            }
        }
    }
    return layers;
}

struct Buffers {
    std::array<prefill::Block, max_tokens * top_k / 16 + experts> blocks{};
    std::array<prefill::ExpertKind, experts> kinds{};
};

struct Measurement {
    std::array<double, samples> times{};
    std::uint64_t padded = 0;
    std::uint64_t makespan = 0;

    double median() {
        std::sort(times.begin(), times.end());
        return times[samples / 2];
    }
};

void warm_up(const Layers& layers, unsigned tokens, const prefill::TileBinPacker& packer,
             Buffers& buffers, Measurement& measurement) {
    for (const auto& counts : layers) {
        const auto plan = packer.pack(counts, buffers.blocks, buffers.kinds);
        if (plan.status != prefill::Status::Ok || plan.useful_tokens != tokens * top_k) {
            std::abort();
        }
        measurement.padded += plan.padded_tokens;
        measurement.makespan += plan.makespan;
    }
}

double time_sample(const Layers& layers, const prefill::TileBinPacker& packer,
                   Buffers& buffers, std::uint64_t& checksum) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (unsigned r = 0; r < repetitions; ++r) {
        for (const auto& counts : layers) {
            const auto plan = packer.pack(counts, buffers.blocks, buffers.kinds);
            checksum += plan.block_count + plan.makespan + buffers.blocks[0].valid_tokens;
        }
    }
    const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
    return elapsed.count() / (repetitions * layer_count);
}

double reduction(std::uint64_t previous, std::uint64_t current) {
    return previous == 0 ? 0.0 : 100.0 * (1.0 - static_cast<double>(current)
                                               / static_cast<double>(previous));
}

}  // namespace

int main() {
    const prefill::TileBinPacker fixed({lanes, cutoff, prefill::Policy::Fixed64});
    const prefill::TileBinPacker adaptive({lanes, cutoff, prefill::Policy::Adaptive});
    Buffers buffers;
    std::uint64_t checksum = 0;
    std::printf("E=%zu top_k=%u W=%u cutoff=%u layers=%u samples=%u repetitions=%u\n",
                experts, top_k, lanes, cutoff, layer_count, samples, repetitions);
    std::puts("T     fixed64_us/layer  adaptive_us/layer  adaptive_Mroutes/s  "
              "FLOPs_saved_%  padding_removed_%  makespan_saved_%");
    for (unsigned tokens = 64; tokens <= max_tokens; tokens *= 2) {
        const auto layers = make_layers(tokens);
        Measurement base, tuned;
        warm_up(layers, tokens, fixed, buffers, base);
        warm_up(layers, tokens, adaptive, buffers, tuned);
        for (unsigned s = 0; s < samples; ++s) {
            const bool reverse = s % 2 != 0;
            (reverse ? tuned : base).times[s] =
                time_sample(layers, reverse ? adaptive : fixed, buffers, checksum);
            (reverse ? base : tuned).times[s] =
                time_sample(layers, reverse ? fixed : adaptive, buffers, checksum);
        }
        const auto useful = tokens * top_k * layer_count;
        const double latency = tuned.median();
        std::printf("%-5u %16.3f  %17.3f  %18.1f  %13.2f  %17.2f  %16.2f\n",
                    tokens, base.median(), latency, tokens * top_k / latency,
                    reduction(base.padded, tuned.padded),
                    reduction(base.padded - useful, tuned.padded - useful),
                    reduction(base.makespan, tuned.makespan));
    }
    std::printf("checksum=%llu\n", static_cast<unsigned long long>(checksum));
}
