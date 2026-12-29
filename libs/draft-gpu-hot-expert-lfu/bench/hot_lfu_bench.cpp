#include "hot_lfu/cache.hpp"
#include "workload.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using workload::Batch;
using workload::experts;
constexpr int slots = 32;
constexpr int ghosts = 96;
constexpr int period = 2048;
constexpr std::size_t steps = 262'144;
constexpr std::size_t repeats = 7;
constexpr auto requests = steps * Batch{}.size();

struct StaticTopK {
    std::array<int, experts> index{};

    StaticTopK() {
        index.fill(-1);
        for (int i = 0; i < slots; ++i) index[i] = i;
    }

    void probe(const Batch& ids, Batch& out) const {
        for (std::size_t i = 0; i < ids.size(); ++i) out[i] = index[ids[i]];
    }
};

struct Lru : StaticTopK {
    std::array<int, experts> prev{};
    std::array<int, experts> next{};
    int oldest = 0;
    int newest = slots - 1;

    Lru() {
        for (int i = 0; i < slots; ++i) {
            prev[i] = i - 1;
            next[i] = i + 1;
        }
        next[newest] = -1;
    }

    void unlink(int id) {
        if (prev[id] == -1) oldest = next[id];
        else next[prev[id]] = next[id];
        if (next[id] == -1) newest = prev[id];
        else prev[next[id]] = prev[id];
    }

    void append(int id) {
        prev[id] = newest;
        next[id] = -1;
        next[newest] = id;
        newest = id;
    }

    void probe(const Batch& ids, Batch& out) {
        // All policies observe the same start-of-batch residency. Touch hits
        // first, then load every miss in routing order after the batch.
        StaticTopK::probe(ids, out);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (out[i] >= 0) {
                unlink(ids[i]);
                append(ids[i]);
            }
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (out[i] < 0) {
                const int victim = oldest;
                unlink(victim);
                index[ids[i]] = index[victim];
                index[victim] = -1;
                append(ids[i]);
            }
        }
    }
};

struct ShadowLfu {
    hot_lfu::Cache cache{{experts, slots, ghosts, period}};

    ShadowLfu() {
        for (int e = 0; e < slots; ++e) (void)cache.seed(e);
    }

    void probe(const Batch& ids, Batch& out) {
        std::array<hot_lfu::Candidate, Batch{}.size()> candidates;
        const auto n = cache.probe_batch(ids, out, candidates);
        for (std::size_t i = 0; i < n; ++i) (void)cache.promote(candidates[i].expert);
    }
};

struct Result {
    double ns;
    double hit_percent;
};

template<class Policy>
Result measure(const std::vector<Batch>& trace) {
    std::array<double, repeats> times{};
    std::uint64_t expected_hits = 0;
    std::uint64_t expected_sum = 0;
    for (std::size_t run = 0; run <= repeats; ++run) {
        Policy policy;
        std::uint64_t hits = 0;
        std::uint64_t sum = 0;
        Batch out{};
        const auto start = std::chrono::steady_clock::now();
        for (const auto& ids : trace) {
            policy.probe(ids, out);
            for (int slot : out) {
                hits += (slot >= 0);
                sum += static_cast<unsigned>(slot + 1);
            }
        }
        const auto stop = std::chrono::steady_clock::now();
        if (run == 0) {
            expected_hits = hits;
            expected_sum = sum;
        } else {
            if (expected_hits != hits || expected_sum != sum)
                throw std::logic_error("inconsistent replay");
            times[run - 1] = std::chrono::duration<double, std::nano>(stop - start).count();
        }
    }
    std::sort(times.begin(), times.end());
    return {times[repeats / 2] / requests, (100.0 * expected_hits) / requests};
}

void report(const char* name, Result result) {
    std::printf("  %-16s  %6.2f ns/expert  %8.2f M expert/s  %6.2f%% GPU hits\n",
                name, result.ns, 1000.0 / result.ns, result.hit_percent);
}

void benchmark(bool shifting) {
    workload::Trace generator(shifting);
    std::vector<Batch> trace(steps);
    for (auto& batch : trace) batch = generator.next();

    const auto fixed = ::measure<StaticTopK>(trace);
    const auto recent = ::measure<Lru>(trace);
    const auto hot = ::measure<ShadowLfu>(trace);
    std::puts(shifting ? "Shifting Zipf" : "Zipf");
    ::report("Static Top-K", fixed);
    ::report("LRU", recent);
    ::report("LFU+ShadowGhost", hot);
    std::printf("  LFU gain  %+.2f pp vs static, %+.2f pp vs LRU\n",
                hot.hit_percent - fixed.hit_percent, hot.hit_percent - recent.hit_percent);
}

}  // namespace

int main() {
    std::printf("E=%d S=%d G=%d period=%d, %zu top-four batches, median of %zu runs\n",
                experts, slots, ghosts, period, steps, repeats);
    ::benchmark(false);
    ::benchmark(true);
}
