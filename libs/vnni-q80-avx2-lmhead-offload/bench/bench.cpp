// SPDX-License-Identifier: MIT
#include "data.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace lmhead;

std::size_t number(std::string_view s, std::size_t lo, std::size_t hi) {
    std::size_t n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size() || n < lo || n > hi)
        throw std::invalid_argument("argument out of range");
    return n;
}

template<class W, class X>
void measure(Projector& p, std::string_view name, std::size_t v, std::size_t m, std::size_t reps) {
    Data data;
    const auto weights = data.rows<W>(v);
    const auto states = data.rows<X>(m);
    std::vector<Result> out(m);
    std::vector<double> samples(reps);
    auto run = [&] {
        if (p.project(weights, states, out) != Status::ok) throw std::runtime_error("projection failed");
    };

    run();
    run();
    using clock = std::chrono::steady_clock;
    for (auto& ms : samples) {
        const auto start = clock::now();
        run();
        ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    const double ms = (samples[(reps - 1) / 2] + samples[reps / 2]) / 2;
    const double bandwidth = static_cast<double>(weights.size() * sizeof(W)) / (ms * 1e6);
    double check = 0;
    for (const auto& row : out) check += row.logsumexp + row.top[0].id;
    const auto backend = p.backend();
    const auto isa = backend == Backend::scalar ? "scalar" :
                     backend == Backend::avx_vnni && std::is_same_v<X, Q8_0> ? "avx-vnni" : "avx2";
    std::cout << name << ',' << isa << ',' << p.threads() << ',' << v << ',' << m << ','
              << reps << ',' << std::fixed << std::setprecision(3) << ms << ','
              << bandwidth << ',' << check << '\n' << std::flush;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 5) throw std::invalid_argument("too many arguments");
    const auto threads = argc >= 2 ? number(argv[1], 1, max_threads) : 4;
    const auto v = argc >= 3 ? number(argv[2], top_k, max_vocab) : 32768;
    const auto m = argc >= 4 ? number(argv[3], 1, max_batch) : 1;
    const auto reps = argc >= 5 ? number(argv[4], 1, 10000) : 9;
    Projector p(threads);
    std::cout << "weights/states,isa,threads,V,M,reps,median_ms,GB/s,checksum\n";
    measure<Q8_0, float>(p, "Q8_0/FP32", v, m, reps);
    measure<BF16, float>(p, "BF16/FP32", v, m, reps);
    measure<Q8_0, Q8_0>(p, "Q8_0/Q8_0", v, m, reps);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\nusage: lmhead_bench [threads [V [M [repetitions]]]]\n";
    return 1;
}
