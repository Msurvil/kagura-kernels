#include "ddr5/tuner.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <exception>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

namespace ddr5 {
namespace {

using Clock = std::chrono::steady_clock;

std::size_t passes_per_sample(std::size_t minimum, std::size_t bytes) {
    // Even very small user workloads must span multiple ticks of a coarse clock.
    return 1 + (std::max<std::size_t>(minimum, 64 * 1024) - 1) / bytes;
}

struct Dataset {
    std::vector<Word> storage;
    std::vector<Word> indices;

    Kernel prepare(const PrefetchSweepConfig& config, Pattern pattern, std::size_t bytes) {
        storage.resize(bytes / sizeof(Word) + words_per_line - 1);
        void* address = storage.data();
        std::size_t space = storage.size() * sizeof(Word);
        auto* aligned = static_cast<Word*>(std::align(line_bytes, bytes, address, space));
        std::span<Word> data(aligned, bytes / sizeof(Word));
        std::mt19937 random(config.seed);
        for (auto& word : data) word = static_cast<Word>(random());

        if (pattern == Pattern::stream) return Kernel::stream(data);
        if (pattern == Pattern::columns) return Kernel::columns(data, config.row_bytes / line_bytes);
        indices.resize(bytes / line_bytes);
        std::iota(indices.begin(), indices.end(), Word{0});
        for (auto n = indices.size(); n > 1; --n) {
            const auto j = (std::uint64_t{random()} * n) >> 32;
            std::swap(indices[n - 1], indices[static_cast<std::size_t>(j)]);
        }
        return Kernel::indirect(data, indices);
    }
};

struct alignas(line_bytes) Sample {
    Clock::time_point begin;
    Clock::time_point end;
    bool mismatch = false;
    std::exception_ptr error;
};

// One team per case. Barriers publish the job, then the per-worker measurements.
// The coordinator never touches the workers' data or runs on their timed path.
class Team {
public:
    Team(const Workers& workers, const PrefetchSweepConfig& config, Pattern pattern, WorkingSet set)
        : gate_(static_cast<std::ptrdiff_t>(workers.count + 1)), samples_(workers.count),
          passes_(passes_per_sample(config.min_sample_bytes, set.bytes)),
          lines_(static_cast<double>(set.bytes / line_bytes) * static_cast<double>(passes_) *
                 static_cast<double>(workers.count)) {
        pool_.reserve(workers.count);
        try {
            for (std::size_t i = 0; i < workers.count; ++i) {
                pool_.emplace_back([&, i, pattern, set] {
                    auto& sample = samples_[i];
                    try {
                        if (workers.setup) workers.setup(i);
                        Dataset data;
                        const auto kernel = data.prepare(config, pattern, set.bytes);
                        const auto expected = kernel.reference();
                        if (kernel.run() != expected) throw std::runtime_error("warmup mismatch");
                        gate_.arrive_and_wait();
                        serve(sample, kernel, expected);
                    } catch (...) {
                        sample.error = std::current_exception();
                        gate_.arrive_and_drop();
                    }
                });
            }
        } catch (...) {
            for (auto i = pool_.size(); i < workers.count; ++i) gate_.arrive_and_drop();
            gate_.arrive_and_wait();
            stop();
            throw;
        }
        gate_.arrive_and_wait();
    }

    ~Team() { stop(); }

    double measure(Prefetch choice) {
        for (const auto& sample : samples_)
            if (sample.error) std::rethrow_exception(sample.error);
        choice_ = choice;
        gate_.arrive_and_wait();
        gate_.arrive_and_wait();
        auto first = samples_.front().begin;
        auto last = samples_.front().end;
        for (const auto& sample : samples_) {
            if (sample.mismatch) throw std::runtime_error("kernel checksum mismatch");
            first = std::min(first, sample.begin);
            last = std::max(last, sample.end);
        }
        return std::chrono::duration<double, std::nano>(last - first).count() / lines_;
    }

private:
    void serve(Sample& sample, const Kernel& kernel, Checksum expected) noexcept {
        for (;;) {
            gate_.arrive_and_wait();
            if (stopping_) return;
            bool mismatch = false;
            sample.begin = Clock::now();
            for (std::size_t p = 0; p < passes_; ++p) {
                std::atomic_signal_fence(std::memory_order_acq_rel);
                mismatch |= kernel.run(choice_) != expected;
            }
            sample.end = Clock::now();
            sample.mismatch = mismatch;
            gate_.arrive_and_wait();
        }
    }

    void stop() noexcept {
        stopping_ = true;
        gate_.arrive_and_wait();
        for (auto& thread : pool_) thread.join();
    }

    std::barrier<> gate_;
    std::vector<Sample> samples_;
    std::vector<std::thread> pool_;
    std::size_t passes_;
    double lines_;
    Prefetch choice_;
    bool stopping_ = false;
};

} // namespace

std::vector<SweepResult> PrefetchAutotuner::sweep(const Workers& workers) const {
    if (!workers.count || workers.count >= static_cast<std::size_t>(std::barrier<>::max()))
        throw std::invalid_argument("invalid worker count");
    std::vector<SweepResult> results;
    for (auto set : config_.working_sets) {
        for (auto pattern : config_.patterns) {
            Team team(workers, config_, pattern, set);
            results.push_back(tune(pattern, set, [&](Prefetch p) { return team.measure(p); }));
        }
    }
    return results;
}

} // namespace ddr5
