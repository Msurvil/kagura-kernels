#include "graph_golden/runner.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace gg = graph_golden;

namespace {

constexpr std::uint32_t seed = 0x6d2b79f5u;
constexpr std::size_t width = 1024, cases = 64, rounds = 128;

std::vector<float> samples(gg::Id inputs) {
    std::uint32_t state = seed;
    std::vector<float> data(inputs * width * cases);
    for (std::size_t i = 0; i < data.size(); ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float v = static_cast<float>(state >> 8) * 0x1p-23f - 1;
        // Keep the bias away from product cancellation in the bounded-ULP suites.
        data[i] = (i / width) % inputs == 2 ? v + (v < 0 ? -1.25f : 1.25f) : v;
    }
    return data;
}

std::size_t measure(const char* name, const gg::Graph& graph, gg::Tolerance limits) {
    const gg::Program plain(graph), fused(graph, gg::Fusion::enabled);
    if (fused.instruction_count() >= plain.instruction_count()) {
        std::cerr << name << " did not fuse\n";
        return 0;
    }
    const auto data = samples(graph.input_count);
    const auto stride = graph.input_count * width;
    std::vector<float> work(gg::workspace_size(plain, fused, width));
    std::vector<gg::Report> reports(plain.output_count());
    const auto run = [&](std::size_t i) {
        const auto inputs = std::span{data}.subspan(i * stride, stride);
        return gg::check(plain, fused, width, inputs, work, reports, limits);
    };

    std::uint32_t ulps = 0;
    double absolute = 0, cosine = 1;
    for (std::size_t i = 0; i < cases; ++i) {
        if (!run(i)) {
            std::cerr << name << " failed on warm-up case " << i << '\n';
            return 0;
        }
        for (const auto& report : reports) {
            ulps = std::max(ulps, report.max_ulps);
            absolute = std::max(absolute, report.max_abs);
            cosine = std::min(cosine, report.cosine);
        }
    }

    std::size_t passed = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t round = 0; round < rounds; ++round)
        for (std::size_t i = 0; i < cases; ++i)
            passed += run(i);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    constexpr auto pairs = rounds * cases;
    const double rate = pairs / elapsed.count();
    std::cout << name << " ops=" << plain.instruction_count() << "->" << fused.instruction_count()
              << " pass=" << passed << '/' << pairs << "  " << std::fixed << std::setprecision(2)
              << rate << " pairs/s  " << 1e6 / rate << " us/pair  "
              << rate * static_cast<double>(width * reports.size()) / 1e6 << " Mvalues/s"
              << "  max_ulps=" << ulps << " max_abs=" << std::scientific << std::setprecision(6)
              << absolute << " min_cosine=" << std::fixed << std::setprecision(16) << cosine << '\n';
    return passed;
}

} // namespace

int main() {
    using gg::Op;
    constexpr gg::Tolerance rounded{2, 0x1p-21, 0.999999999999};
    std::cout << "seed=" << seed << " width=" << width << " cases=" << cases
              << " rounds=" << rounds << '\n';
    auto passed = measure("add_relu", {2, {{Op::add, {0, 1}}, {Op::relu, {2}}}, {3}}, {});
    passed += measure("mul_add", {3, {{Op::mul, {0, 1}}, {Op::add, {3, 2}}}, {4}}, rounded);
    passed += measure("residual", {3, {
        {Op::mul, {0, 1}}, {Op::add, {2, 3}}, {Op::relu, {4}},
        {Op::add, {0, 1}}, {Op::relu, {6}}, {Op::add, {5, 7}}
    }, {5, 8}}, rounded);
    constexpr auto total = 3 * rounds * cases;
    std::cout << "Overall " << passed << '/' << total << " (" << std::defaultfloat
              << 100.0 * static_cast<double>(passed) / total << "% pass)\n";
    return passed == total ? 0 : 1;
}
