#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

#include "spin_park/controller.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Pool = spin_park::AdaptiveSpinParkController;

// A blocking baseline with the same persistent threads and one task per worker.
class CvPool {
public:
    explicit CvPool(std::size_t workers) {
        threads_.reserve(workers);
        try {
            for (std::size_t i = 0; i < workers; ++i) {
                threads_.emplace_back([this, i] { run(i); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~CvPool() { stop(); }
    std::size_t worker_count() const { return threads_.size(); }

    template<class Fn>
    void dispatch_and_wait(std::size_t n, Fn fn) {
        std::unique_lock lock(mutex_);
        remaining_ = n;
        callback_ = [](void* context, std::size_t i) { (*static_cast<Fn*>(context))(i); };
        context_ = &fn;
        ++epoch_;
        ready_.notify_all();
        done_.wait(lock, [&] { return remaining_ == 0; });
    }

private:
    void run(std::size_t i) {
        std::unique_lock lock(mutex_);
        std::size_t seen = 0;
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || seen != epoch_; });
            if (stopping_) {
                return;
            }
            seen = epoch_;
            lock.unlock();
            callback_(context_, i);
            lock.lock();
            if (--remaining_ == 0) {
                done_.notify_one();
            }
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& t : threads_) {
            t.join();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    bool stopping_ = false;
    std::size_t epoch_ = 0, remaining_ = 0;
    void* context_ = nullptr;
    void (*callback_)(void*, std::size_t) = nullptr;
};

double process_cpu_us() {
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    const auto ticks = [](FILETIME t) {
        return (static_cast<std::uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
    };
    return static_cast<double>(ticks(kernel) + ticks(user)) / 10.0;
#else
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) != 0) {
        throw std::runtime_error("process CPU clock failed");
    }
    return static_cast<double>(t.tv_sec) * 1e6 + static_cast<double>(t.tv_nsec) / 1e3;
#endif
}

using Samples = std::vector<std::int64_t>;
void report_latency(const char* label, Samples& samples) {
    std::sort(samples.begin(), samples.end());
    const auto percentile = [&](std::size_t p) {
        return static_cast<long long>(samples[(samples.size() * p - 1) / 100]);
    };
    std::printf("  %-10s n=%zu  p50=%lld  p95=%lld  p99=%lld ns\n", label,
                samples.size(), percentile(50), percentile(95), percentile(99));
}

struct alignas(64) Timestamp {
    Clock::time_point value;
};

template<class Controller, class OnIdle>
void measure(const char* name, Controller& pool, std::size_t rounds, OnIdle on_idle) {
    const auto workers = pool.worker_count();
    constexpr std::size_t batch = 10000;
    const auto noop = [](std::size_t) {};
    for (int i = 0; i < 100; ++i) {
        pool.dispatch_and_wait(workers, noop);
    }
    const auto start = Clock::now();
    for (std::size_t i = 0; i < batch; ++i) {
        pool.dispatch_and_wait(workers, noop);
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    on_idle();

    constexpr std::array short_gaps{500us, 625us, 750us, 550us, 700us, 600us, 650us};
    constexpr std::array long_gaps{1000us, 1750us, 1250us, 2000us, 1500us, 1100us, 1600us};
    std::vector<Timestamp> timestamps(workers);
    Samples active, cold;
    active.reserve(rounds * workers * short_gaps.size());
    cold.reserve(rounds * workers);
    const auto sample = [&](Samples& results) {
        const auto submitted = Clock::now();
        pool.dispatch_and_wait(workers, [&](std::size_t i) {
            timestamps[i].value = Clock::now();
        });
        for (const auto& t : timestamps) {
            results.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  t.value - submitted).count());
        }
        return submitted;
    };

    for (std::size_t r = 0; r < rounds; ++r) {
        std::this_thread::sleep_for(4ms);
        auto last = sample(cold);
        for (auto gap : (r / 10) % 2 == 0 ? short_gaps : long_gaps) {
            std::this_thread::sleep_until(last + gap);
            last = sample(active);
        }
        on_idle();
    }

    // Split the cost of entering idle from steady-state process CPU time.
    pool.dispatch_and_wait(workers, noop);
    const double before = process_cpu_us();
    on_idle();
    std::this_thread::sleep_for(10ms);
    const double settled = process_cpu_us();
    const auto idle_start = Clock::now();
    std::this_thread::sleep_for(1s);
    const double cpu = process_cpu_us() - settled;
    const double wall = std::chrono::duration<double, std::micro>(Clock::now() - idle_start).count();
    const double percent = cpu * 100 / wall;

    std::printf("%s  %.0f dispatches/s\n", name, batch / seconds);
    report_latency("active", active);
    report_latency("after idle", cold);
    std::printf("  idle entry (10 ms) %.1f CPU us, steady (%.0f ms) %.1f CPU us (%.1f%%)\n",
                settled - before, wall / 1000, cpu, percent);
    if constexpr (std::is_same_v<Controller, Pool>) {
        if (pool.parked_workers() != workers || percent >= 0.05) {
            throw std::runtime_error("idle CPU check failed, expected all parked and <0.05%");
        }
    }
}

std::size_t parse_count(std::string_view text, std::size_t limit) {
    std::size_t count = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, count);
    if (result.ec != std::errc{} || result.ptr != end || count == 0 || count > limit) {
        throw std::invalid_argument("expected workers in [1,256] and rounds in [1,10000]");
    }
    return count;
}
} // namespace

int main(int argc, char** argv) try {
    const auto workers = argc > 1 ? parse_count(argv[1], 256) : std::size_t{3};
    const auto rounds = argc > 2 ? parse_count(argv[2], 10000) : std::size_t{100};
    const bool timed = argc > 3 && std::string_view(argv[3]) == "--tpause";
    if (argc > 4 || (argc == 4 && !timed)) {
        throw std::invalid_argument("usage: spin_park_bench [workers [rounds [--tpause]]]");
    }
    std::printf("workers=%zu rounds=%zu, submit to each worker callback\n", workers, rounds);
    {
        CvPool pool(workers);
        measure("pure CV", pool, rounds, [] {});
    }
    {
        Pool pool(workers, {2000, 2000, 1.0, timed});
        std::printf("tpause=%s\n", pool.tpause_enabled() ? "on" : "off");
        measure("fixed spin (2000 us)", pool, rounds, [] {});
    }
    {
        Pool pool(workers, {500, 2000, 1.25, timed});
        measure("adaptive spin-park", pool, rounds, [&] { pool.end_round(); });
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
