#include "check.hpp"
#include "ttft/report.hpp"

#include <sstream>

namespace {

// Enumerate every route for two tokens and two draws each. Compare linear
// work quantities before the nonlinear fork/join takes a maximum.
void enumerate(double exponent, std::array<double, 3> probabilities) {
    auto config = test::unit_config();
    config.model = {1, 3, 2, 8, 12, 64, 1, 1};
    config.zipf_exponent = exponent;
    const ttft::Simulator simulator(config);
    ttft::Work average;
    for (unsigned route = 0; route < 81; ++route) {
        auto digits = route;
        double weight = 1;
        std::array<ttft::ExpertId, 4> trace{};
        for (auto& id : trace) {
            id = static_cast<ttft::ExpertId>(digits % 3);
            digits /= 3;
            weight *= probabilities[id];
        }
        const auto r = simulator.replay({2}, ttft::Architecture::stacked, trace);
        average.active.vram += weight * r.work.active.vram;
        average.active.ram += weight * r.work.active.ram;
        average.active.nvme += weight * r.work.active.nvme;
        average.cpu_experts += weight * r.work.cpu_experts;
        average.h2d_bytes += weight * r.work.h2d_bytes;
        average.gpu_flops += weight * r.work.gpu_flops;
    }
    const auto expected = simulator.simulate({2}, ttft::Architecture::stacked).work;
    test::near(average.active.vram, expected.active.vram);
    test::near(average.active.ram, expected.active.ram);
    test::near(average.active.nvme, expected.active.nvme);
    test::near(average.cpu_experts, expected.cpu_experts);
    test::near(average.h2d_bytes, expected.h2d_bytes);
    test::near(average.gpu_flops, expected.gpu_flops);
}

std::string render(const ttft::Simulator& simulator) {
    std::array<ttft::Result, 21> results;
    std::size_t i = 0;
    for (auto n : ttft::prompt_sweep) {
        for (auto arch : test::architectures) {
            results[i++] = simulator.simulate({n, n / 4, n / 8}, arch);
        }
    }
    std::ostringstream stream;
    ttft::write_report(stream, results, ttft::Format::csv);
    return stream.str();
}

} // namespace

int main() {
    ::enumerate(0, {1.0 / 3, 1.0 / 3, 1.0 / 3});
    ::enumerate(1, {6.0 / 11, 3.0 / 11, 2.0 / 11});
    const ttft::Simulator simulator;
    const auto reference = ::render(simulator);
    test::check(reference == ::render(simulator));
    test::check(reference == ::render(ttft::Simulator{}));

    auto config = test::unit_config();
    config.model.layers = 3;
    config.chunk_tokens = 5;
    const ttft::Simulator certain(config);
    std::array<ttft::ExpertId, 3 * 17> trace{};
    for (auto arch : test::architectures) {
        const ttft::Request req{17, 4, 2};
        const auto a = certain.simulate(req, arch);
        const auto b = certain.replay(req, arch, trace);
        const auto c = certain.replay(req, arch, trace);
        test::check(a.ttft_ms == b.ttft_ms && b.ttft_ms == c.ttft_ms);
        test::check(a.work.h2d_bytes == b.work.h2d_bytes);
        test::check(a.work.cpu_flops == b.work.cpu_flops);
        test::check(a.sol_pct == b.sol_pct);
    }
}
