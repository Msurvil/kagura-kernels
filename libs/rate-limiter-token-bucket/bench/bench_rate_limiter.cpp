#include <rate_limiter/rate_limiter.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
using namespace rate_limiter;

struct Timing {
    Clock::time_point begin;
    Clock::time_point end;
    std::uint64_t grants;
};

struct Sample {
    double ns_per_op;
    double million_per_second;
};

double elapsed_ns(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::nano>(end - start).count();
}

template<std::size_t N, class Limiter>
Sample measure(Limiter& limiter, std::uint32_t iterations) {
    std::array<Timing, N> timings{};
    std::barrier start(static_cast<std::ptrdiff_t>(N));
    {
        std::array<std::jthread, N> workers;
        for (std::size_t i = 0; i < N; ++i) {
            workers[i] = std::jthread([&, i] {
                std::uint64_t grants = 0;
                start.arrive_and_wait();
                const auto begin = Clock::now();
                for (std::uint32_t j = 0; j < iterations; ++j) {
                    grants += limiter.try_acquire(1, minute + second).allowed;
                }
                timings[i] = {begin, Clock::now(), grants};
            });
        }
    }

    auto first = timings.front().begin;
    auto last = timings.front().end;
    double worker_ns = 0;
    for (const auto& timing : timings) {
        if (timing.grants != iterations) {
            throw std::runtime_error("Benchmark exhausted its budget");
        }
        worker_ns += elapsed_ns(timing.begin, timing.end);
        first = std::min(first, timing.begin);
        last = std::max(last, timing.end);
    }
    const auto checks = static_cast<double>(iterations) * N;
    return {worker_ns / checks, checks * 1'000.0 / elapsed_ns(first, last)};
}

template<std::size_t N, class Factory>
void report(std::string_view name, std::uint32_t iterations, Factory create) {
    std::array<Sample, 5> samples{};
    for (auto& sample : samples) {
        auto limiter = create(static_cast<std::uint32_t>(N) * iterations);
        sample = measure<N>(limiter, iterations);
    }
    std::sort(samples.begin(), samples.end(), [](Sample a, Sample b) {
        return a.million_per_second < b.million_per_second;
    });
    const auto median = samples[samples.size() / 2];
    std::cout << std::left << std::setw(18) << name << std::right << std::setw(8) << N
              << std::setw(12) << median.ns_per_op
              << std::setw(16) << median.million_per_second << '\n';
}

template<std::size_t N>
void run() {
    report<N>("token bucket", 1'000'000, [](std::uint32_t budget) {
        return AtomicTokenBucket({budget, budget, minute});
    });
    report<N>("sliding counter", 1'000'000, [](std::uint32_t budget) {
        return AtomicSlidingWindowCounter(budget, minute);
    });
    report<N>("dual RPM + TPM", 100'000, [](std::uint32_t budget) {
        return DualRateLimiter(budget, budget);
    });
}
} // namespace

int main() {
    std::cout << "Shared limiter, successful unit charges, median throughput trial of five\n"
              << "limiter            threads       ns/op      M checks/s\n"
              << std::fixed << std::setprecision(2);
    run<1>();
    run<4>();
}
