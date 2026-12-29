// SPDX-License-Identifier: MIT
#include <moe_kld/ranker.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace moe_kld;
using Bytes = std::uint64_t;

constexpr std::array solvers{solve_uniform, solve_greedy_marginal, solve_exact_dp};

void check(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}

void near(double a, double b, std::string_view message) {
    if (!(std::abs(a - b) <= 1e-11 * std::max(1.0, std::abs(b)))) {
        std::ostringstream description;
        description.precision(17);
        description << message << " (got " << a << ", expected " << b << ')';
        throw std::runtime_error(description.str());
    }
}

template<class Exception = std::invalid_argument, class F>
void rejects(F f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

double mass(const std::vector<double>& row, std::size_t count) {
    const double total = std::accumulate(row.begin(), row.end(), 0.0);
    return std::accumulate(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(count), 0.0) / total;
}

void verify(const Problem& p, Weights w, const Allocation& a) {
    check(a.layers.size() == p.frequencies.size(), "wrong layer count");
    Bytes left = p.vram_budget_bytes;
    double saved = 0, hits = 0;
    for (std::size_t i = 0; i < a.layers.size(); ++i) {
        const auto& l = a.layers[i];
        const auto& row = p.frequencies[i];
        check(l.k_lo >= p.min_dyn, "safety floor violated");
        check(l.k_hi <= row.size() && l.k_lo <= row.size() - l.k_hi, "expert cap violated");
        check(l.k_hi <= left / p.bytes_hi, "high tier over budget");
        left -= l.k_hi * p.bytes_hi;
        check(l.k_lo <= left / p.bytes_lo, "low tier over budget");
        left -= l.k_lo * p.bytes_lo;
        const double quality = p.delta_kld[i] * mass(row, l.k_hi);
        const double coverage = mass(row, l.k_hi + l.k_lo);
        near(l.expected_kld_saved, quality, "layer KLD");
        near(l.vram_hit, coverage, "layer hit");
        hits += coverage;
        saved += quality;
    }
    check(a.bytes_used == p.vram_budget_bytes - left, "wrong byte count");
    near(a.expected_kld_saved, saved, "total KLD");
    near(a.mean_vram_hit, hits / static_cast<double>(a.layers.size()), "mean hit");
    near(a.utility, w.w_qual * saved + w.w_speed * hits, "utility");
}

// Independent enumeration directly in (hi, lo) and byte space.
double brute_force(const Problem& p, Weights w, std::size_t l, Bytes left, bool uniform = false) {
    if (l == p.frequencies.size()) {
        return 0;
    }
    double best = -std::numeric_limits<double>::infinity();
    const auto experts = p.frequencies.front().size();
    for (std::size_t hi = 0; hi <= experts - p.min_dyn; ++hi) {
        for (std::size_t lo = p.min_dyn; hi + lo <= experts; ++lo) {
            const Bytes cost = hi * p.bytes_hi + lo * p.bytes_lo;
            const auto count = uniform ? p.frequencies.size() : 1;
            if (cost > left / count) {
                break;
            }
            double u = 0;
            for (std::size_t i = l; i < l + count; ++i) {
                u += w.w_qual * p.delta_kld[i] * mass(p.frequencies[i], hi) +
                     w.w_speed * mass(p.frequencies[i], hi + lo);
            }
            if (!uniform) {
                u += brute_force(p, w, l + 1, left - cost);
            }
            best = std::max(best, u);
        }
    }
    return best;
}

Problem profile(std::mt19937& rng, std::size_t layers, std::size_t experts) {
    const Bytes b = 1 + rng() % 23;
    const Bytes a = b + rng() % 25;
    const std::size_t floor = rng() % (1 + experts / 2);
    const Bytes budget = layers * floor * b + rng() % (layers * (experts - floor) * a + 1);
    Problem p{{}, {}, a, b, budget, floor};
    for (std::size_t l = 0; l < layers; ++l) {
        const double skew = 0.15 + static_cast<double>(rng() % 2000) / 1000;
        const double sensitivity = std::pow(10.0, static_cast<double>(rng() % 4000) / 1000 - 2);
        p.delta_kld.push_back(sensitivity);
        auto& row = p.frequencies.emplace_back();
        for (std::size_t r = 1; r <= experts; ++r) {
            row.push_back(std::pow(static_cast<double>(r), -skew));
        }
    }
    return p;
}

void constraints() {
    std::mt19937 rng(137);
    auto p = profile(rng, 8, 32);
    p.min_dyn = 22;
    p.bytes_lo = 33;
    p.bytes_hi = 43;
    const Bytes floor = p.min_dyn * p.bytes_lo * p.frequencies.size();
    for (auto extra : {0u, 1u, 32u, 33u, 42u, 43u, 1234u, 3439u, 3440u, 8000u}) {
        p.vram_budget_bytes = floor + extra;
        for (auto solve : solvers) {
            const auto a = solve(p, {});
            verify(p, {}, a);
            if (extra < 33) {
                check(a.bytes_used == floor, "only the floor fits");
            }
        }
    }
    p.min_dyn = 32;
    for (auto solve : solvers) {
        verify(p, {}, solve(p, {}));
    }
    p.min_dyn = 0;
    p.vram_budget_bytes = 0;
    for (auto solve : solvers) {
        verify(p, {}, solve(p, {}));
    }
}

void infeasible() {
    Problem p{{{3, 2, 1}, {1, 1, 1}}, {1, 2}, 15, 10, 39, 2};
    for (auto solve : solvers) {
        rejects([&] { (void)solve(p, {}); });
    }
    p.min_dyn = 4;
    p.vram_budget_bytes = 9999;
    for (auto solve : solvers) {
        rejects([&] { (void)solve(p, {}); });
    }
}

void dominance_500() {
    std::mt19937 rng(123456);
    int strict_dp = 0, strict_greedy = 0;
    for (int sample = 0; sample < 500; ++sample) {
        const auto layers = 2 + rng() % 14;
        const auto experts = 4 + rng() % 32;
        const Problem p = profile(rng, layers, experts);
        const Weights w{static_cast<double>(1 + rng() % 300) / 100.0,
                        static_cast<double>(1 + rng() % 300) / 100.0};
        const auto u = solve_uniform(p, w);
        const auto g = solve_greedy_marginal(p, w);
        const auto d = solve_exact_dp(p, w);
        for (const auto* a : {&u, &g, &d}) {
            verify(p, w, *a);
        }
        for (const auto& row : u.layers) {
            check(row.k_hi == u.layers.front().k_hi && row.k_lo == u.layers.front().k_lo,
                  "uniform split varies by layer");
        }
        near(u.utility, brute_force(p, w, 0, p.vram_budget_bytes, true), "uniform optimum");
        check(d.utility >= g.utility && g.utility >= u.utility, "dominance failed on sample " +
                                                              std::to_string(sample));
        strict_dp += d.utility > g.utility;
        strict_greedy += g.utility > u.utility;
    }
    check(strict_dp > 0 && strict_greedy > 0, "no strict solver improvements");
    std::cout << "500 profiles, DP > greedy on " << strict_dp << ", greedy > uniform on "
              << strict_greedy << '\n';
}

void brute_force_cases() {
    std::mt19937 rng(4277);
    auto p = profile(rng, 4, 12);
    p.bytes_hi = 13;
    p.bytes_lo = 8;
    p.min_dyn = 2;
    for (const Bytes budget : {89u, 177u, 281u, 359u}) {
        p.vram_budget_bytes = budget;
        const Weights w{1.2, 0.7};
        const auto result = solve_exact_dp(p, w);
        verify(p, w, result);
        near(result.utility, brute_force(p, w, 0, budget), "4x12 exhaustive optimum");
    }
    for (int i = 0; i < 200; ++i) {
        auto small = profile(rng, 3, 5);
        if (i % 3 == 0) {
            small.frequencies[0] = {3, 3, 1, 0, 0};
            small.delta_kld[1] = 0;
        }
        if (i % 4 == 0) {
            small.bytes_hi = small.bytes_lo;
        }
        const Weights w{double(i % 5), double(i % 7)};
        const auto a = solve_exact_dp(small, w);
        verify(small, w, a);
        near(a.utility, brute_force(small, w, 0, small.vram_budget_bytes), "small optimum");
    }
}

void zero_sensitivity() {
    Problem p{{{3, 2, 1}, {1, 1, 1}}, {0, 0}, 4, 3, 22, 1};
    for (auto solve : solvers) {
        for (const auto w : {Weights{}, Weights{1, 0}, Weights{0, 0}}) {
            const auto result = solve(p, w);
            verify(p, w, result);
            for (auto& l : result.layers) {
                check(l.k_hi == 0, "zero sensitivity should not use high slots");
            }
        }
    }
    p.delta_kld[0] = 1;
    for (auto solve : {solve_exact_dp, solve_greedy_marginal}) {
        const auto a = solve(p, {});
        check(a.layers[0].k_hi == 2 && a.layers[1].k_hi == 0, "mixed zero sensitivity");
    }
}

void deterministic() {
    Problem p{{{2, 1, 1}, {2, 1, 1}, {2, 1, 1}}, {1, 1, 1}, 3, 2, 9, 1};
    for (auto solve : solvers) {
        const auto a = solve(p, {});
        verify(p, {}, a);
        for (int i = 0; i < 20; ++i) {
            check(a == solve(p, {}), "unstable tie");
        }
    }
    check(solve_greedy_marginal(p).layers[0].k_hi == 1, "greedy should prefer first layer");
}

void flat_routing() {
    Problem p{{{1, 1, 1, 1}, {7, 7, 7, 7}, {4, 4, 4, 4}}, {0.5, 1, 0}, 8, 5, 0, 1};
    for (Bytes high : {5u, 8u, 17u}) {
        p.bytes_hi = high;
        for (Bytes budget = 15; budget <= 15 + high * 9; ++budget) {
            p.vram_budget_bytes = budget;
            for (const auto w : {Weights{1, 0}, Weights{0, 1}, Weights{1, 1}, Weights{3, 5}}) {
                const auto a = solve_exact_dp(p, w);
                verify(p, w, a);
                near(a.utility, brute_force(p, w, 0, budget), "flat routing optimum");
                check(a.layers[2].k_hi == 0, "unnecessary high slot");
            }
        }
    }
    p = {std::vector(40, std::vector(256, 1.0)), std::vector(40, 10.0 / 33),
         43, 33, 122880, 22};
    const auto a = solve_exact_dp(p);
    verify(p, {}, a);
    // Both tiers earn one unit of utility per 33 * 256 budget units.
    near(a.utility, static_cast<double>(p.vram_budget_bytes) / (33 * 256), "tied densities");
}

void greedy_fallback() {
    // A lo move earns 0.5/2, a hi move 0.55/3. Only one fits.
    const Problem p{{{1, 1}}, {0.1}, 3, 2, 5, 1};
    const auto a = solve_greedy_marginal(p);
    check(a == solve_uniform(p) && a.layers[0].k_hi == 1, "uniform guard was lost");
    near(a.utility, 1.05, "fallback utility");
}

void validation() {
    const Problem valid{{{5, 4, 1}, {7, 2, 1}}, {0.1, 1}, 4, 3, 17, 1};
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    const auto invalid = [&](Problem p, Weights w = {}) {
        for (auto solve : solvers) {
            rejects([&] { (void)solve(p, w); });
        }
    };
    invalid({});
    auto p = valid;
    p.delta_kld.pop_back();
    invalid(p);
    for (auto row : std::vector<std::vector<double>>{
             {}, {3}, {1, 2, 0}, {0, 0, 0}, {2, 0, -1}, {inf, 2, 1}, {3, nan, 1}}) {
        p = valid;
        p.frequencies[1] = row;
        invalid(p);
    }
    for (auto value : {-1.0, nan, inf}) {
        p = valid;
        p.delta_kld[0] = value;
        invalid(p);
        invalid(valid, {value, 0});
        invalid(valid, {0, value});
    }
    p = valid;
    p.bytes_lo = 0;
    invalid(p);
    p.bytes_lo = 5;
    invalid(p);
    p = valid;
    p.delta_kld[0] = std::numeric_limits<double>::max();
    rejects<std::overflow_error>([&] { (void)solve_exact_dp(p, {2, 1}); });
}

void units_and_overflow() {
    const auto max = std::numeric_limits<Bytes>::max();
    Problem p{{{9, 8, 7, 6}, {8, 7, 6, 4}}, {1, 2}, 40, 30, 169, 1};
    const auto a = solve_exact_dp(p);
    check(a == solve_exact_dp({p.frequencies, p.delta_kld, 40, 30, 160, 1}), "GCD rounding");
    near(a.utility, brute_force(p, {}, 0, p.vram_budget_bytes), "GCD optimum");
    p.bytes_hi = 9'017'753;
    p.bytes_lo = 6'920'601;
    p.vram_budget_bytes = 39'000'000;
    const auto sparse = solve_exact_dp(p);
    verify(p, {}, sparse);
    near(sparse.utility, brute_force(p, {}, 0, p.vram_budget_bytes), "coprime optimum");
    p.bytes_hi = max;
    p.bytes_lo = max / 4 + 1;
    p.vram_budget_bytes = max;
    for (auto solve : solvers) {
        verify(p, {}, solve(p, {}));
    }
    p.min_dyn = 2;
    for (auto solve : solvers) {
        rejects([&] { (void)solve(p, {}); });
    }
    p.bytes_lo = 1;
    p.min_dyn = 0;
    near(solve_exact_dp(p).utility, 2.0, "full coverage beats one high slot");
    p.frequencies[1] = {8, 0, 0, 0};
    for (auto solve : solvers) {
        verify(p, {}, solve(p, {}));
    }
    near(solve_exact_dp(p).utility, 3.0, "one max-sized slot fits exactly");
}

void pareto_csv() {
    constexpr Bytes mib = 1ULL << 20;
    const Problem p{{{4, 2, 1, 1}}, {1}, 5 * mib, 3 * mib, 12 * mib, 1};
    constexpr std::array<Weights, 6> weights{{{1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}, {0, 1}, {2, 1}}};
    const auto points = sweep_pareto_frontier(p, weights);
    check(points.size() == 2, "duplicate or missing Pareto point");
    near(points[0].allocation.mean_vram_hit, 1, "speed endpoint");
    near(points[1].allocation.expected_kld_saved, 0.5, "quality endpoint");
    near(points[1].allocation.mean_vram_hit, 0.875, "secondary tie breaker");
    for (const auto& point : points) {
        verify(p, point.weights, point.allocation);
        near(point.allocation.utility, brute_force(p, point.weights, 0, p.vram_budget_bytes),
             "Pareto optimality");
    }
    std::ostringstream csv;
    write_slot_csv(csv, p, points[1].allocation);
    check(csv.str() == "layer,k_hi,k_lo,hi_vram_mb,lo_vram_mb,expected_kld_saved,vram_hit_pct\n"
                       "0,1,2,5,6,0.5,87.5\n", "CSV contents");
    rejects([&] { (void)sweep_pareto_frontier(p, std::array{Weights{0, 0}}); });
}

} // namespace

int main(int argc, char** argv) {
    using Test = std::pair<std::string_view, void (*)()>;
    constexpr Test tests[] = {
        {"constraints", constraints}, {"infeasible", infeasible},
        {"dominance_500", dominance_500}, {"brute_force", brute_force_cases},
        {"zero_sensitivity", zero_sensitivity}, {"deterministic", deterministic},
        {"greedy_fallback", greedy_fallback}, {"validation", validation},
        {"units_and_overflow", units_and_overflow}, {"pareto_csv", pareto_csv},
        {"flat_routing", flat_routing}};
    for (const auto& [name, run] : tests) {
        if (argc == 2 && name == argv[1]) {
            try {
                run();
                return 0;
            } catch (const std::exception& e) {
                std::cerr << name << " failed: " << e.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "Expected a registered test name\n";
    return 2;
}
