// SPDX-License-Identifier: MIT
#include "fixture.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace fixture;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr std::size_t H = 5120, I = 2304, MiB = 1024 * 1024;
constexpr std::size_t min_bytes = 256 * MiB;
constexpr unsigned samples = 5;

void wait_parked(Pool& pool) {
    auto deadline = Clock::now() + 5s;
    while (pool.parked_workers() != pool.workers()) {
        if (Clock::now() > deadline) throw std::runtime_error("park timed out");
        std::this_thread::sleep_for(10us);
    }
}

void wakeup(Pool& pool) {
    std::array<double, 101> times{};
    for (auto& us : times) {
        pool.park_idle();
        wait_parked(pool);
        std::this_thread::sleep_for(1ms);
        auto start = Clock::now();
        pool.begin_round();
        us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
    pool.end_round();
    wait_parked(pool);
    std::sort(times.begin(),times.end());
    std::cout << "park_idle() -> begin_round() all-worker wake median " << times[50]
              << " us, p95 " << times[95] << " us\n";
#ifdef __linux__
    std::this_thread::sleep_for(10ms);
    auto start = Clock::now();
    auto cpu = std::clock();
    std::this_thread::sleep_for(500ms);
    const double elapsed_cpu = double(std::clock() - cpu) / CLOCKS_PER_SEC;
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << "parked process CPU " << 100.0*elapsed_cpu/elapsed << "%\n";
#endif
}

void measure(Pool& pool, const char* name, std::span<const Format> pattern, Random& rng) {
    std::size_t total = 0;
    std::vector<Expert> ring;
    do {
        for (auto f : pattern) {
            ring.emplace_back(f,H,I,rng);
            total += ring.back().bytes();
        }
    } while (total < min_bytes);

    // Rotate complete groups even when a wave crosses the end of the ring.
    // No expert appears twice within a wave at these dimensions.
    for (std::size_t m : {1,4,5}) {
        const auto k = pattern.size();
        auto in = activations(H*m,rng);
        std::vector<float> out(H*m*k);
        std::vector<ExpertSlotView> slots(m*k);
        const auto waves = (ring.size() + slots.size() - 1) / slots.size();
        const auto experts = waves * slots.size();
        const double bytes = double(total) / ring.size() * experts;
        std::size_t cursor = 0;
        auto sweep = [&] {
            auto start = Clock::now();
            for (std::size_t w = 0; w < waves; ++w) {
                for (std::size_t j = 0; j < slots.size(); ++j) {
                    slots[j] = ring[cursor].view(j/k);
                    if (++cursor == ring.size()) cursor = 0;
                }
                if (!pool.run_layer_mixed(slots, in, out)) throw std::runtime_error("bad layer");
            }
            return std::chrono::duration<double>(Clock::now() - start).count();
        };

        pool.begin_round();
        sweep();
        std::array<double,samples> times{};
        for (auto& t : times) t = sweep();
        pool.end_round();
        std::sort(times.begin(),times.end());
        const double seconds = times[times.size()/2];
        const auto checksum = std::accumulate(out.begin(), out.end(), 0.0);
        if (!std::isfinite(checksum) || checksum == 0) throw std::runtime_error("invalid output");
        std::size_t gate = 0, down = 0;
        for (std::size_t id = 0; id < pool.workers(); ++id) {
            const auto t = pool.worker_tiles(id);
            gate += t.gate_up != 0;
            down += t.down != 0;
        }
        if (gate != std::min(pool.workers(), slots.size()*I/32) ||
            down != std::min(pool.workers(), slots.size()*H/32))
            throw std::runtime_error("incomplete worker participation");
        std::cout << std::setw(10) << name << std::setw(4) << m << std::setw(4) << k
                  << std::setw(7) << total/MiB << std::setw(12) << seconds*1000/experts
                  << std::setw(10) << bytes/seconds/1e9 << std::setw(6) << gate << "/" << down
                  << std::setw(15) << checksum << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) try {
    Config config{H,I,15,5};
    if (argc == 2) config.workers = std::stoul(argv[1]);
    else if (argc != 1) throw std::invalid_argument("usage: bench_mixed_expert_pool [worker_limit]");
    Pool pool(config);
    const char* names[] = {"auto","scalar","AVX2","AVX-VNNI"};
    std::cout << std::fixed << std::setprecision(3)
              << "H=" << H << " I=" << I << " backend=" << names[int(pool.backend())]
              << " workers=" << pool.workers() << " pinned=" << pool.pinned_workers()
              << " WAITPKG=" << has_waitpkg() << '\n';
    wakeup(pool);
    std::cout << "Cold rotation, median of " << samples << " sweeps, packed weight GB/s\n"
              << "    format   M   K    MiB   ms/expert      GB/s  W13/W2       checksum\n";
    Random rng;
    const char* labels[] = {"MXFP4","IQ2_XXS","IQ1_S"};
    for (auto& f : formats) measure(pool, labels[int(f)], {&f,1}, rng);
    measure(pool,"mixed",formats,rng);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
