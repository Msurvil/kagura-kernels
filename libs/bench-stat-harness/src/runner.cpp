#include "bench_stat/runner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bench_stat {

BenchRunner::BenchRunner(RunnerOptions options) : options_(options) {
    if (options.warmup.count() < 0 || options.target_sample.count() <= 0 ||
        options.target_time.count() <= 0 || options.min_samples == 0 ||
        options.min_samples > options.max_samples || options.max_iterations == 0) {
        throw std::invalid_argument("invalid runner duration, sample count or iteration limit");
    }
}

Benchmark BenchRunner::measure(std::string name, const std::function<void(std::size_t)>& batch) const {
    if (name.empty()) throw std::invalid_argument("benchmark name must not be empty");
    using Clock = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::duration<double, std::nano>;
    const auto timed = [&](std::size_t iterations) {
        const auto start = Clock::now();
        batch(iterations);
        return Nanoseconds(Clock::now() - start).count();
    };

    std::size_t iterations = 1;
    const double target = Nanoseconds(options_.target_sample).count();
    const auto warmup_start = Clock::now();
    double elapsed;
    for (;;) {
        elapsed = timed(iterations);
        if (elapsed < target * 0.9 && iterations < options_.max_iterations) {
            // Cap growth to avoid overshooting on a noisy first clock read.
            const double ratio = target / std::max(elapsed, 1.0);
            const auto factor = static_cast<std::size_t>(std::clamp(std::ceil(ratio), 2.0, 16.0));
            iterations = iterations > options_.max_iterations / factor
                ? options_.max_iterations : iterations * factor;
        } else if (Clock::now() - warmup_start >= options_.warmup) {
            break;
        }
    }

    const double desired = std::ceil(Nanoseconds(options_.target_time).count() / std::max(elapsed, 1.0));
    const auto count = desired >= static_cast<double>(options_.max_samples)
        ? options_.max_samples : std::max(options_.min_samples, static_cast<std::size_t>(desired));

    Benchmark result{std::move(name), iterations, {}};
    result.samples_ns.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        result.samples_ns.push_back(timed(iterations) / static_cast<double>(iterations));
    }
    return result;
}

} // namespace bench_stat
