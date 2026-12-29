#pragma once

#include "graph_fuser/replay.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace graph_fuser::bench {

inline constexpr Word verification_rounds = 32;
inline constexpr Word warmup_rounds = 8;
inline constexpr std::size_t batches = 5;

constexpr std::size_t measurement_rounds(std::size_t batch_size) {
    return warmup_rounds + batches * batch_size;
}

template<class Function>
double measure_ns(std::size_t rounds, Function&& round) {
    using Clock = std::chrono::steady_clock;
    std::array<double, batches> samples{};
    for (Word i = 0; i < warmup_rounds; ++i) {
        round(i);
    }
    for (auto& sample : samples) {
        const auto begin = Clock::now();
        for (std::size_t i = 0; i < rounds; ++i) {
            round(static_cast<Word>(i));
        }
        const auto end = Clock::now();
        sample = std::chrono::duration<double, std::nano>(end - begin).count() /
                 static_cast<double>(rounds);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

inline void verify_stats(const ReplayStats& stats, const Plan& plan, std::size_t rounds) {
    const auto counts = count_round(plan);
    if (stats.rounds != rounds || stats.launches != rounds * counts.launches ||
        stats.eager_copies != rounds * counts.eager_copies ||
        stats.host_syncs != rounds * counts.host_syncs() ||
        stats.parameter_uploads != rounds || stats.instantiations != counts.launches ||
        stats.live_instantiations != 0) {
        throw std::runtime_error("replay counters disagree with the validated plan");
    }
}

template<class Replay>
void verify(Replay& split, Replay& fused, const Plan& a, const Plan& b, std::size_t interval) {
    auto input = make_input(923);
    for (Word i = 0; i < verification_rounds; ++i) {
        const auto params = make_parameters(i);
        const auto expected = reference_round(input, params, interval);
        if (split.replay(input, params) != expected || fused.replay(input, params) != expected) {
            throw std::runtime_error("replay differs from the scalar reference");
        }
        input = expected;
    }
    verify_stats(split.stats(), a, verification_rounds);
    verify_stats(fused.stats(), b, verification_rounds);
}

inline void counts(const Plan& a, const Plan& b) {
    const auto split = count_round(a);
    const auto fused = count_round(b);
    std::cout << "40 layers, " << split.host_barriers << " CPU routing points per round\n"
              << "  Split -> Fused    graph launches " << split.launches << " -> " << fused.launches
              << "    eager copies " << split.eager_copies << " -> " << fused.eager_copies
              << "    host syncs " << split.host_syncs() << " -> " << fused.host_syncs()
              << "    submission gaps " << split.submission_gaps() << " -> " << fused.submission_gaps()
              << '\n';
}

inline void times(std::string_view label, double split, double fused) {
    std::cout << std::fixed << std::setprecision(5)
              << "  " << label << " (median of " << batches << " batches)\n"
              << "    Split " << split / layer_count << " ns/layer   " << split / 1000 << " us/round\n"
              << "    Fused " << fused / layer_count << " ns/layer   " << fused / 1000 << " us/round\n"
              << "    Split - Fused " << (split - fused) / layer_count << " ns/layer\n";
}

} // namespace graph_fuser::bench
