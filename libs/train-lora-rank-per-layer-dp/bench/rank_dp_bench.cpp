#include "rank_dp/allocator.hpp"
#include "rank_dp/spectrum.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

using namespace rank_dp;

std::vector<Module> workload() {
    constexpr std::uint64_t hidden = 4096, kv = 1024, expanded = 11008;
    struct Shape {
        const char* name;
        std::uint64_t in, out;
    };
    constexpr Shape shapes[] = {
        {"q", hidden, hidden}, {"k", hidden, kv}, {"v", hidden, kv}, {"o", hidden, hidden},
        {"gate", hidden, expanded}, {"up", hidden, expanded}, {"down", expanded, hidden}
    };
    std::mt19937_64 rng(149);
    std::vector<Module> modules;
    for (int layer = 0; layer < 40; ++layer) {
        for (const auto& shape : shapes) {
            const double amplitude = 1 + static_cast<double>(rng() % 100) / 10;
            const double offset = 1 + static_cast<double>(rng() % 16);
            std::array<double, 96> values{};
            for (std::size_t j = 0; j < values.size(); ++j) {
                values[j] = amplitude / (offset + static_cast<double>(j));
            }
            modules.push_back({"layers." + std::to_string(layer) + "." + shape.name,
                               shape.in, shape.out, tail_errors(values), rng() % 2 ? 8u : 16u});
        }
    }
    return modules;
}

template<class Solve>
double measure(int batch, Solve solve) {
    using Clock = std::chrono::steady_clock;
    solve();
    std::array<double, 9> times{};
    for (auto& sample : times) {
        const auto start = Clock::now();
        for (int i = 0; i < batch; ++i) {
            solve();
        }
        sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / batch;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void run(Allocator& solver, Unit unit) {
    Budget budget{unit, 0};
    double initial = 0;
    for (const auto& module : solver.modules()) {
        const auto c = cost(module, 8);
        budget.limit += unit == Unit::parameters ? c.parameters : c.bytes;
        initial += module.errors.front();
    }
    Allocation u, g, d;
    const auto uniform_ms = measure(1000, [&] { solver.uniform(budget, u); });
    const auto greedy_ms = measure(100, [&] { solver.greedy(budget, g); });
    const auto dp_ms = measure(1, [&] { solver.exact(budget, d); });
    if (!(d.error <= g.error && g.error <= u.error && u.error <= initial)) {
        throw std::logic_error("unexpected objective ordering");
    }

    std::cout << "40 layers x 7 modules, " << budget.limit
              << (unit == Unit::parameters ? " parameters" : " bytes")
              << "\nsolver      ms/solve  modules/s       spend     residual    reduction  vs uniform\n";
    const auto report = [&](const char* name, const Allocation& out, double ms) {
        const auto spend = unit == Unit::parameters ? out.cost.parameters : out.cost.bytes;
        if (spend > budget.limit || out.ranks.size() != solver.modules().size()) {
            throw std::logic_error("infeasible allocation");
        }
        std::cout << std::left << std::setw(10) << name << std::right << std::fixed
                  << std::setw(10) << std::setprecision(6) << ms
                  << std::setw(11) << std::setprecision(0)
                  << static_cast<double>(out.ranks.size()) * 1000 / ms
                  << std::setw(12) << spend << std::setw(13) << std::setprecision(5) << out.error
                  << std::setw(11) << std::setprecision(3) << 100 * (1 - out.error / initial) << '%'
                  << std::setw(11) << 100 * (1 - out.error / u.error) << "%\n";
    };
    report("uniform", u, uniform_ms);
    report("greedy", g, greedy_ms);
    report("exact", d, dp_ms);
}

} // namespace

int main() {
    rank_dp::Allocator solver(workload());
    run(solver, rank_dp::Unit::parameters);
    run(solver, rank_dp::Unit::bytes);
}
