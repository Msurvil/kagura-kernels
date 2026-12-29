#include "prefill_io/timeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

using namespace prefill_io;
constexpr std::size_t expert_count = 128;
constexpr std::size_t layer_count = 32;
constexpr std::uint64_t mib = 1024 * 1024;
constexpr Limits limits{64 * mib, 4};
constexpr Timing timing{15'000, 1750, 24'000, 45'000, 4'000};
using Layer = std::array<Expert, expert_count>;
using Batch = std::array<Layer, layer_count>;

void check_status(Status status) {
    if (status != Status::Ok) {
        std::cerr << "Scheduler error " << static_cast<int>(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

std::uint32_t draw(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// Four distinct experts per token. Half the candidate draws concentrate
// on one quarter of the experts. Each chunk extends the same routing trace.
void prepare(Batch& batch, std::size_t tokens) {
    std::uint32_t seed = 0x549adc71;
    for (auto& layer : batch) {
        auto state = seed;
        seed += 0xb5297a4du;
        for (std::size_t id = 0; id < layer.size(); ++id) {
            const auto bytes = (1 + draw(state) % 3) * 4 * mib;
            layer[id] = {0, bytes, id % 8 >= 6, id % 8 >= 4};
        }
        for (std::size_t token = 0; token < tokens; ++token) {
            std::array<std::size_t, 4> chosen{};
            for (std::size_t k = 0; k < chosen.size(); ++k) {
                const auto end = chosen.begin() + static_cast<std::ptrdiff_t>(k);
                std::size_t id;
                do {
                    const auto sample = draw(state);
                    id = (sample & 128) ? 96 + sample % 32 : sample % expert_count;
                } while (std::find(chosen.begin(), end, id) != end);
                chosen[k] = id;
                ++layer[id].tok_cnt;
            }
        }
    }
}

double latency_us(WaveScheduler& plan, const Batch& batch, std::uint64_t& checksum) {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t repeats = 128;
    std::array<double, 9> samples{};
    for (double& sample : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            for (const auto& layer : batch) {
                check_status(plan.plan(layer, limits));
                checksum += plan.waves().size() + plan.compute_order().back();
            }
        }
        const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
        sample = elapsed.count() / (repeats * layer_count);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark(std::size_t tokens, std::uint64_t& checksum) {
    Batch batch;
    prepare(batch, tokens);
    WaveScheduler plan(expert_count);
    TimelineEvaluator sim(expert_count);
    double active = 0, serial_ms = 0, id_ms = 0, wave_ms = 0, busy_ms = 0;
    std::uint64_t peak = 0;
    for (const auto& layer : batch) {
        check_status(plan.plan(layer, limits));
        active += static_cast<double>(plan.compute_order().size());
        check_status(sim.evaluate(plan, timing, Policy::Sequential));
        serial_ms += sim.metrics().makespan_ms();
        check_status(sim.evaluate(plan, timing, Policy::IdPrefetch));
        id_ms += sim.metrics().makespan_ms();
        check_status(sim.evaluate(plan, timing, Policy::Waves));
        wave_ms += sim.metrics().makespan_ms();
        busy_ms += static_cast<double>(sim.metrics().gpu_busy_ns) / 1'000'000;
        peak = std::max(peak, sim.metrics().peak_staging_bytes);
    }
    const auto us = latency_us(plan, batch, checksum);
    std::cout << tokens << ' ' << std::fixed << std::setprecision(1) << active / layer_count
              << ' ' << std::setprecision(3) << us << ' ' << std::setprecision(0) << 1e6 / us
              << ' ' << std::setprecision(2) << serial_ms / layer_count << ' ' << id_ms / layer_count
              << ' ' << wave_ms / layer_count << ' ' << 100 * (1 - busy_ms / serial_ms)
              << ' ' << 100 * (1 - busy_ms / wave_ms) << ' ' << peak / mib
              << ' ' << serial_ms / wave_ms << ' ' << id_ms / wave_ms << '\n';
}

} // namespace

int main() {
    std::uint64_t checksum = 0;
    std::cout << "T active plan_us layers/s serial_ms id_prefetch_ms wave_ms "
                 "serial_idle% wave_idle% peak_MiB serial/wave id/wave\n";
    for (std::size_t tokens = 64; tokens <= 2048; tokens *= 2) {
        benchmark(tokens, checksum);
    }
    std::cout << "checksum " << checksum << '\n';
}
