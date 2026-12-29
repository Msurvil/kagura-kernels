#include <fpm/fixed_precision_map.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

constexpr std::size_t queries = 16384;
constexpr std::size_t passes = 64;
constexpr std::size_t samples = 9;

std::uint32_t next(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

fpm::Tier assignment(std::uint32_t layer, std::uint32_t id, std::uint32_t tiers) {
    return static_cast<fpm::Tier>((layer * 71 + id * 37 + (id >> 3)) % tiers);
}

void benchmark(std::uint32_t layers, std::uint32_t experts, std::uint32_t tiers) {
    std::vector<std::uint64_t> costs(tiers);
    for (std::uint32_t tier = 0; tier < tiers; ++tier) {
        costs[tier] = (tier + 1) * 4096;
    }
    fpm::Builder builder(layers, experts, costs);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t id = 0; id < experts; ++id) {
            builder.set(layer, id, assignment(layer, id, tiers));
        }
    }
    const auto map = builder.build();
    std::uint32_t seed = 0x67d43b19;
    std::vector<fpm::Expert> keys(queries);
    std::vector<fpm::Tier> expected(queries);
    for (std::size_t i = 0; i < queries; ++i) {
        keys[i] = {next(seed) % layers, next(seed) % experts};
        expected[i] = assignment(keys[i].layer, keys[i].expert_id, tiers);
    }

    // Each pass writes a fresh slice. Check every result outside the timer.
    std::vector<fpm::Tier> results(queries * passes);
    auto measure = [&](const char* path, std::size_t batch, auto run) {
        using Clock = std::chrono::steady_clock;
        std::array<double, samples> ns{};
        for (std::size_t trial = 0; trial <= samples; ++trial) {
            std::ranges::fill(results, 255);
            const auto begin = Clock::now();
            for (std::size_t offset = 0; offset < results.size(); offset += queries) {
                run(results.data() + offset);
            }
            const auto elapsed = Clock::now() - begin;
            for (std::size_t offset = 0; offset < results.size(); offset += queries) {
                if (!std::equal(expected.begin(), expected.end(), results.data() + offset)) {
                    throw std::runtime_error("Incorrect benchmark result");
                }
            }
            if (trial != 0) {
                ns[trial - 1] = std::chrono::duration<double, std::nano>(elapsed).count() /
                                static_cast<double>(results.size());
            }
        }
        std::ranges::sort(ns);
        const auto median = ns[samples / 2];
        std::cout << layers << 'x' << experts << ' ' << unsigned(map.bits_per_entry())
                  << ' ' << std::setw(7) << path << ' ' << std::setw(2) << batch
                  << ' ' << std::setw(8) << std::setprecision(2) << 1000.0 / median
                  << ' ' << std::setw(8) << std::setprecision(4) << median << '\n';
    };

    measure("single", 1, [&](fpm::Tier* out) {
        for (std::size_t i = 0; i < queries; ++i) {
            out[i] = map.lookup(keys[i].layer, keys[i].expert_id);
        }
    });
    using Backend = fpm::BatchBackend;
    for (const auto backend : {Backend::scalar, Backend::avx2}) {
        if (backend == Backend::avx2 && !fpm::avx2_available()) {
            continue;
        }
        for (const std::size_t n : {8, 16, 32, 64}) {
            measure(backend == Backend::scalar ? "scalar" : "avx2", n, [&](fpm::Tier* out) {
                for (std::size_t i = 0; i < queries; i += n) {
                    if (!map.lookup_batch({keys.data() + i, n}, {out + i, n}, backend)) {
                        throw std::runtime_error("Unexpected batch rejection");
                    }
                }
            });
        }
    }
}

} // namespace

int main() {
    std::cout << std::fixed << "AVX2 available: " << std::boolalpha << fpm::avx2_available()
              << "\nshape bits path n Mlookups/s ns/lookup\n";
    for (const auto tiers : {4u, 16u}) {
        benchmark(40, 128, tiers);
        benchmark(64, 256, tiers);
    }
}
