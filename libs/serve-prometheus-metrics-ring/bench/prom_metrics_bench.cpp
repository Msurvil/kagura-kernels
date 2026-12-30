#include "prom_metrics/inference.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t rounds = 7;
constexpr std::size_t iterations = 100000;
constexpr std::size_t scrapes = 10000;
constexpr std::array<std::uint64_t, 16> trace{
    500, 1000, 16500, 22000, 3000, 10000, 50001, 57000,
    130000, 260000, 400000, 1000000, 1240000, 3000000, 7210000, 25000};

double median(std::array<double, rounds> times) {
    std::sort(times.begin(), times.end());
    return times[rounds / 2];
}

template<std::size_t Workers>
void benchmark_observe() {
    prom_metrics::Registry registry;
    prom_metrics::InferenceMetrics serving(registry);
    auto& histogram = serving.ttft.histogram;
    std::array<double, rounds> latency{}, throughput{};
    for (std::size_t round = 0; round <= rounds; ++round) {
        std::array<std::thread, Workers> threads;
        std::array<Clock::time_point, Workers> begins{}, ends{};
        std::barrier start(Workers);
        for (std::size_t id = 0; id < Workers; ++id) {
            threads[id] = std::thread([&, id] {
                start.arrive_and_wait();
                begins[id] = Clock::now();
                for (std::size_t i = 0; i < iterations; ++i) {
                    histogram.observe(trace[(i + id) % trace.size()]);
                }
                ends[id] = Clock::now();
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        if (round == 0) {
            continue;
        }
        const auto elapsed = *std::max_element(ends.begin(), ends.end()) -
                             *std::min_element(begins.begin(), begins.end());
        double worker_ns = 0;
        for (std::size_t i = 0; i < Workers; ++i) {
            worker_ns += std::chrono::duration<double, std::nano>(ends[i] - begins[i]).count();
        }
        latency[round - 1] = worker_ns / (Workers * iterations);
        throughput[round - 1] = (Workers * iterations) /
                                std::chrono::duration<double, std::micro>(elapsed).count();
    }
    constexpr auto calls = (rounds + 1) * iterations * Workers;
    static_assert(iterations % trace.size() == 0);
    constexpr auto sum = std::accumulate(trace.begin(), trace.end(), std::uint64_t{0});
    if (histogram.count() != calls || histogram.sum() != sum * (calls / trace.size())) {
        throw std::runtime_error("Unexpected histogram totals");
    }
    std::cout << Workers << " thread(s), observe: " << median(latency) << " ns/op per worker, "
              << median(throughput) << " M observations/s aggregate\n";
}

void benchmark_scrape() {
    prom_metrics::Registry registry;
    prom_metrics::InferenceMetrics metrics(registry, {{"model", "decoder-8b"}, {"worker", "0"}});
    metrics.requests.inc(123456);
    metrics.active_requests.set(24);
    metrics.queue_depth.set(7);
    metrics.kv_hit_ratio.set(0.8125);
    metrics.vram_bytes.set(34359738368.0);
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto value = trace[i % trace.size()];
        metrics.ttft.histogram.observe(value);
        metrics.tpot.histogram.observe(value / 25);
    }
    std::array<double, rounds> times{};
    std::string text;
    registry.render_prometheus(text);
    std::size_t bytes = 0;
    for (auto& time : times) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < scrapes; ++i) {
            registry.render_prometheus(text);
            bytes += text.size();
        }
        time = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / scrapes;
    }
    std::cout << "Full Prometheus scrape (" << bytes / rounds / scrapes << " bytes): "
              << median(times) << " us/render\n";
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(2)
              << "Median of " << rounds << " rounds, " << iterations
              << " observations per worker or " << scrapes << " scrapes per round\n";
    benchmark_observe<1>();
    benchmark_observe<8>();
    benchmark_scrape();
}
