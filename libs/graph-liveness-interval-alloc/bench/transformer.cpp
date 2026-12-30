#include <gla/planner.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <random>
#include <vector>

namespace {

using std::size_t;
constexpr size_t layers = 40, tokens = 256, hidden = 1024, heads = 16;
constexpr size_t state = 2 * tokens * hidden;
constexpr size_t attention = 2 * heads * tokens * tokens;
constexpr unsigned seed = 20261229;

struct Graph {
    size_t steps = 0;
    std::vector<gla::Tensor> tensors{{state, 0, 64}};
    std::vector<gla::Use> uses;

    size_t op(std::initializer_list<size_t> inputs, size_t bytes, size_t outputs = 1) {
        ++steps;
        for (auto id : inputs) uses.push_back({id, steps});
        const auto first = tensors.size();
        tensors.insert(tensors.end(), outputs, gla::Tensor{bytes, steps, 64});
        return first;
    }
};

Graph transformer() {
    Graph g;
    size_t x = 0;
    for (size_t i = 0; i < layers; ++i) {
        const auto norm = g.op({x}, state);
        const auto q = g.op({norm}, state, 3);
        const auto scores = g.op({q, q + 1}, attention);
        const auto probabilities = g.op({scores}, attention);
        const auto context = g.op({probabilities, q + 2}, state);
        const auto projection = g.op({context}, state);
        const auto residual = g.op({x, projection}, state);
        const auto normalized = g.op({residual}, state);
        const auto expansion = g.op({normalized}, 4 * state);
        const auto gelu = g.op({expansion}, 4 * state);
        const auto contraction = g.op({gelu}, state);
        x = g.op({residual, contraction}, state);
    }
    g.tensors[x].retained = true;
    // Renumber tensors reproducibly without changing the scheduled computation.
    std::mt19937 rng(seed);
    auto original = g.tensors;
    std::vector<size_t> ids(original.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i;
        std::swap(ids[i], ids[rng() % (i + 1)]);
    }
    for (size_t i = 0; i < ids.size(); ++i) g.tensors[ids[i]] = original[i];
    for (auto& use : g.uses) use.tensor = ids[use.tensor];
    return g;
}

} // namespace

int main() {
    const auto graph = transformer();
    const auto n = graph.tensors.size();
    std::vector<gla::Interval> ranges(n);
    std::vector<gla::Scratch> scratch(n);
    std::vector<size_t> offsets(n);
    size_t baseline = 0;
    for (const auto& t : graph.tensors) baseline += t.bytes;
    auto run = [&]() {
        if (gla::analyze(graph.steps, graph.tensors, graph.uses, ranges) != gla::Status::ok)
            std::abort();
        const auto result = gla::plan(ranges, offsets, scratch);
        if (result.status != gla::Status::ok) std::abort();
        return result;
    };
    const auto result = run();
    for (size_t i = 0; i < n; ++i) {
        const auto& a = ranges[i];
        if (offsets[i] % a.alignment || offsets[i] + a.bytes > result.peak_bytes) return 1;
        for (size_t j = 0; j < i; ++j) {
            const auto& b = ranges[j];
            if (a.first <= b.last && b.first <= a.last &&
                offsets[i] < offsets[j] + b.bytes && offsets[j] < offsets[i] + a.bytes) return 1;
        }
    }
    for (int i = 0; i < 10; ++i) run();
    using Clock = std::chrono::steady_clock;
    constexpr int iterations = 200;
    std::array<double, 7> samples{};
    for (auto& us : samples) {
        const auto start = Clock::now();
        for (int i = 0; i < iterations; ++i)
            if (run().peak_bytes != result.peak_bytes) return 1;
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    const auto latency = samples[samples.size() / 2];
    const auto ratio = static_cast<double>(baseline) / static_cast<double>(result.peak_bytes);
    std::cout << "layers=" << layers << " steps=" << graph.steps << " tensors=" << n
              << " seed=" << seed << '\n'
              << "no_reuse_bytes=" << baseline << " peak_bytes=" << result.peak_bytes
              << " live_lower_bound=" << result.lower_bound << " optimal=" << std::boolalpha
              << result.optimal << '\n' << std::fixed << std::setprecision(2)
              << "reduction_ratio=" << ratio << "x saved=" << 100 * (1 - 1 / ratio) << "%\n"
              << "median_us_per_plan=" << latency << " plans_per_second=" << 1e6 / latency << '\n';
    return 0;
}
