// SPDX-License-Identifier: MIT
#include "wddm/graph_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {

constexpr std::uint32_t resident = 1024;
constexpr std::uint32_t pinned = 64;
constexpr std::uint64_t graph_bytes = 1ULL << 20;
constexpr unsigned trace_length = 32'768;
constexpr unsigned passes = 32;
constexpr unsigned requests = trace_length * passes;
constexpr double target_ns = 40.0;

enum class Traffic { pinned_hits, lru_hits, mixed, misses };

constexpr wddm::GraphKey key(std::uint32_t i) {
    return {1U << (i % 8), 128U << (i / 8 % 8), 1ULL << (i / 64 % 8), i / 512};
}

double measure(wddm::GraphCache& cache, const std::array<int, resident>& handles,
               Traffic traffic, const char* name) {
    std::mt19937 random(42);
    std::vector<wddm::GraphKey> trace;
    trace.reserve(trace_length);
    std::uintptr_t expected_sum = 0;
    unsigned expected_hits = 0;
    for (unsigned i = 0; i < trace_length; ++i) {
        auto index = static_cast<std::uint32_t>(random() % resident);
        if (traffic == Traffic::pinned_hits) {
            index %= pinned;
        } else if (traffic == Traffic::lru_hits) {
            index = pinned + static_cast<std::uint32_t>(random() % (resident - pinned));
        } else if (traffic == Traffic::misses || random() % 10 == 0) {
            index += resident;
        }
        trace.push_back(key(index));
        if (index < resident) {
            expected_sum += reinterpret_cast<std::uintptr_t>(&handles[index]);
            ++expected_hits;
        }
    }

    using clock = std::chrono::steady_clock;
    std::array<double, 9> timings{};
    // Discard a complete warmup sample. Time only trace traversal and checksum.
    for (std::size_t sample = 0; sample <= timings.size(); ++sample) {
        const auto before = cache.stats();
        std::uintptr_t sum = 0;
        const auto start = clock::now();
        for (unsigned pass = 0; pass < passes; ++pass) {
            for (const auto& query : trace) {
                sum += reinterpret_cast<std::uintptr_t>(cache.lookup(query));
            }
        }
        const auto end = clock::now();
        const auto after = cache.stats();
        if (sum != expected_sum * passes || after.hits - before.hits != expected_hits * passes ||
            after.misses - before.misses != requests - expected_hits * passes) {
            std::fprintf(stderr, "Incorrect results for %s\n", name);
            std::exit(EXIT_FAILURE);
        }
        if (sample != 0) {
            timings[sample - 1] = std::chrono::duration<double, std::nano>(end - start).count()
                                  / requests;
        }
    }
    std::sort(timings.begin(), timings.end());
    const double median = timings[timings.size() / 2];
    std::printf("%-22s %5.1f%% hits   %6.2f ns/lookup\n", name,
                100.0 * expected_hits / trace_length, median);
    return median;
}

} // namespace

int main(int argc, char** argv) {
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (argc != 1 && !check) {
        std::fprintf(stderr, "Usage: graph_cache_bench [--check]\n");
        return EXIT_FAILURE;
    }
    std::array<int, resident> handles{};
    wddm::GraphCache cache(resident, resident * graph_bytes,
                           [](void*, wddm::GraphHandle) noexcept {});
    for (std::uint32_t i = 0; i < resident; ++i) {
        if (cache.insert(key(i), &handles[i], graph_bytes, i < pinned)
            != wddm::InsertResult::inserted) {
            return EXIT_FAILURE;
        }
    }

    std::printf("%u residents, %u pinned, median of 9 x %u lookups\n", resident, pinned, requests);
    const auto worst = std::max({
        measure(cache, handles, Traffic::pinned_hits, "Pinned hits"),
        measure(cache, handles, Traffic::lru_hits, "Unpinned hits"),
        measure(cache, handles, Traffic::mixed, "Mixed"),
        measure(cache, handles, Traffic::misses, "Misses")
    });
    if (check && worst >= target_ns) {
        std::fprintf(stderr, "Lookup median reached or exceeded %.0f ns\n", target_ns);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
