// SPDX-License-Identifier: MIT
#include "hybrid/round_pool.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;
constexpr int warmups = 2;
constexpr int rounds = 50;
constexpr int layers = 40;
constexpr auto gap = 1000us;

// Each participant writes only its own line. Check the counts after timing.
struct alignas(64) Counter {
    int hits = 0;
};

struct Work {
    Counter* counters;
    void operator()(std::size_t id) const { ++counters[id].hits; }
};

inline void pause_cpu() {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Both baselines use the same caller participation and padded spin join.
// Only workers that miss the optional spin window wait on the CV.
class CvPool {
    static constexpr unsigned stop = std::numeric_limits<unsigned>::max();
    struct alignas(64) Completion {
        std::atomic<unsigned> value{stop};
        bool pinned = false;
    };

public:
    CvPool(std::size_t workers, std::chrono::microseconds spin, bool pin)
        : window_(spin), done_(workers) {
        threads_.reserve(workers);
        try {
            for (std::size_t id = 0; id < workers; ++id) {
                threads_.emplace_back(&CvPool::worker, this, id, pin);
            }
            for (auto& completion : done_) {
                completion.value.wait(stop, std::memory_order_acquire);
                if (pin && !completion.pinned) {
                    throw std::runtime_error("cannot pin CV worker");
                }
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~CvPool() { shutdown(); }

    void begin_round() {}
    void end_round() {}

    void dispatch_sync(std::size_t tasks, Work work) {
        const unsigned token = sequence_.load(std::memory_order_relaxed) + 1;
        work_ = work;
        publish(token);
        work(tasks - 1);
        for (auto& completion : done_) {
            unsigned spins = 0;
            while (completion.value.load(std::memory_order_acquire) != token) {
                if (++spins == 1024) {
                    spins = 0;
                    std::this_thread::yield();
                } else {
                    pause_cpu();
                }
            }
        }
    }

private:
    void publish(unsigned token) {
        {
            std::lock_guard lock(mutex_);
            sequence_.store(token, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void shutdown() {
        publish(stop);
        for (auto& t : threads_) {
            t.join();
        }
    }

    void worker(std::size_t id, bool pin) {
        done_[id].pinned = pin && hybrid::pin_current_thread(static_cast<int>(id));
        done_[id].value.store(0, std::memory_order_release);
        done_[id].value.notify_one();
        unsigned seen = 0;
        for (;;) {
            if (seen && window_.count()) {
                const auto deadline = Clock::now() + window_;
                while (sequence_.load(std::memory_order_relaxed) == seen &&
                       Clock::now() < deadline) {
                    pause_cpu();
                }
            }
            if (sequence_.load(std::memory_order_relaxed) == seen) {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return sequence_.load(std::memory_order_relaxed) != seen; });
            }
            seen = sequence_.load(std::memory_order_acquire);
            if (seen == stop) {
                return;
            }
            work_(id);
            done_[id].value.store(seen, std::memory_order_release);
        }
    }

    std::chrono::microseconds window_;
    std::vector<Completion> done_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable cv_;
    Work work_{};
    alignas(64) std::atomic<unsigned> sequence_{0};
};

double percentile(const std::vector<double>& sorted, std::size_t percent) {
    return sorted[(sorted.size() * percent + 99) / 100 - 1];
}

template<class Pool>
void measure(const char* label, Pool& pool, std::size_t participants) {
    std::vector<Counter> counters(participants);
    std::vector<double> samples;
    std::vector<double> boundaries;
    samples.reserve(rounds * layers);
    boundaries.reserve(rounds);
    for (int round = -warmups; round < rounds; ++round) {
        std::this_thread::sleep_for(gap);
        const auto wake = Clock::now();
        pool.begin_round();
        const auto begin_cost = Clock::now() - wake;
        for (int layer = 0; layer < layers; ++layer) {
            if (layer) {
                std::this_thread::sleep_for(gap);
            }
            const auto start = Clock::now();
            pool.dispatch_sync(participants, Work{counters.data()});
            const auto elapsed = Clock::now() - start;
            if (round >= 0) {
                samples.push_back(Microseconds(elapsed).count());
            }
        }
        const auto park = Clock::now();
        pool.end_round();
        if (round >= 0) {
            boundaries.push_back(Microseconds(begin_cost + (Clock::now() - park)).count());
        }
    }
    for (const auto& counter : counters) {
        if (counter.hits != (rounds + warmups) * layers) {
            throw std::runtime_error("benchmark task count mismatch");
        }
    }
    std::sort(samples.begin(), samples.end());
    std::sort(boundaries.begin(), boundaries.end());
    std::printf("%-22s %9.3f %9.3f %9.3f\n", label, percentile(samples, 50),
                percentile(samples, 95), percentile(samples, 99));
    if constexpr (std::is_same_v<Pool, hybrid::RoundPool>) {
        std::printf("begin_round + end_round p50: %.3f us/round (excluded above)\n",
                    percentile(boundaries, 50));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const unsigned hw = std::thread::hardware_concurrency();
    unsigned workers = hw > 1 ? hw - 1 : 1;
    const bool pin = argc > 1 && std::string_view(argv[argc - 1]) == "--pin";
    if (pin) {
        --argc;
    }
    if (argc > 1) {
        const std::string_view value(argv[1]);
        const char* end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, workers);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || workers == 0 ||
            workers > static_cast<unsigned>(std::numeric_limits<int>::max())) {
            std::fprintf(stderr, "Usage: bench_round_pool [positive-worker-count] [--pin]\n");
            return 1;
        }
    }
    std::printf("%u workers + caller (%s), %d rounds x %d layers, 1.0 ms requested gaps\n",
                workers, pin ? "pinned" : "unpinned", rounds, layers);
    std::printf("%-22s %9s %9s %9s\n", "dispatch + join (us)", "p50", "p95", "p99");
    try {
        const std::size_t participants = std::size_t{workers} + 1;
        hybrid::PoolOptions options;
        if (pin) {
            if (!hybrid::pin_current_thread(static_cast<int>(workers))) {
                throw std::runtime_error("cannot pin caller");
            }
            options.workers.resize(workers);
            for (unsigned i = 0; i < workers; ++i) {
                options.workers[i].cpu = static_cast<int>(i);
            }
        }
        for (auto spin : {0us, 200us}) {
            CvPool baseline(workers, spin, pin);
            measure(spin.count() ? "200 us spin then CV" : "park every layer (CV)",
                    baseline, participants);
        }
        hybrid::RoundPool pool(workers, options);
        for (unsigned i = 0; pin && i < workers; ++i) {
            if (!pool.worker_pinned(i)) {
                throw std::runtime_error("cannot pin round pool worker");
            }
        }
        measure("round-scoped spin", pool, participants);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Benchmark failed: %s\n", error.what());
        return 1;
    }
}
