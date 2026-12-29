// SPDX-License-Identifier: MIT
#include "pool.hpp"
#include <algorithm>
#include <immintrin.h>
#include <stdexcept>
#include <system_error>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace dspark {
namespace {
#if defined(_WIN32)
constexpr unsigned mask_bits = sizeof(DWORD_PTR) * 8;
#else
constexpr unsigned mask_bits = CPU_SETSIZE;
#endif

void check_affinity(int error) {
    if (error) throw std::system_error(error, std::system_category(), "CPU affinity");
}

// Keep short barriers in userspace and park the workers between rounds.
unsigned wait_change(std::atomic<unsigned>& word, unsigned old) noexcept {
    for (int i = 0; i < 4096; ++i) {
        const auto value = word.load(std::memory_order_acquire);
        if (value != old) return value;
        _mm_pause();
    }
    word.wait(old, std::memory_order_acquire);
    return word.load(std::memory_order_acquire);
}
} // namespace

std::vector<unsigned> available_cpus() {
    std::vector<unsigned> result;
#if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system))
        check_affinity(static_cast<int>(GetLastError()));
    for (unsigned cpu = 0; cpu < mask_bits; ++cpu)
        if (process & (DWORD_PTR{1} << cpu)) result.push_back(cpu);
#else
    cpu_set_t allowed;
    check_affinity(pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed));
    for (unsigned cpu = 0; cpu < mask_bits; ++cpu)
        if (CPU_ISSET(cpu, &allowed)) result.push_back(cpu);
#endif
    return result;
}

std::vector<unsigned> plan_affinity(std::span<const unsigned> allowed, PoolConfig config) {
    if (config.reserve_tail_cores >= allowed.size())
        throw std::invalid_argument("Reservation leaves no CPUs");
    for (std::size_t i = 0; i < allowed.size(); ++i)
        if (allowed[i] >= mask_bits || (i && allowed[i] <= allowed[i - 1]))
            throw std::invalid_argument("Invalid or unordered CPU mask");
    const auto limit = allowed.size() - config.reserve_tail_cores;
    const auto n = config.threads ? config.threads : limit;
    if (n > limit) throw std::invalid_argument("Thread count exceeds allowed CPUs");
    return {allowed.begin(), allowed.begin() + static_cast<std::ptrdiff_t>(n)};
}

namespace detail {
Pin::Pin(unsigned cpu) noexcept {
#if defined(_WIN32)
    previous_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
    if (!previous_) error_ = static_cast<int>(GetLastError());
#else
    cpu_set_t selected;
    CPU_ZERO(&selected);
    CPU_SET(cpu, &selected);
    error_ = pthread_getaffinity_np(pthread_self(), sizeof(previous_), &previous_);
    if (!error_) error_ = pthread_setaffinity_np(pthread_self(), sizeof(selected), &selected);
#endif
}
void Pin::check() const { check_affinity(error_); }
Pin::~Pin() {
    if (error_) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), previous_);
#else
    pthread_setaffinity_np(pthread_self(), sizeof(previous_), &previous_);
#endif
}

Pool::Pool(PoolConfig config)
    : cpus_(plan_affinity(available_cpus(), config)),
      ready_(static_cast<std::ptrdiff_t>(cpus_.size() - 1)) {
    threads_.reserve(cpus_.size() - 1);
    try {
        for (std::size_t i = 1; i < cpus_.size(); ++i)
            threads_.emplace_back(&Pool::worker, this, cpus_[i]);
        ready_.wait();
        check_affinity(startup_error_.load());
    } catch (...) {
        shutdown();
        throw;
    }
}

Pool::~Pool() { shutdown(); }

void Pool::shutdown() noexcept {
    stop_ = true;
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    for (auto& thread : threads_) thread.join();
}

void Pool::worker(unsigned cpu) {
    const Pin pin(cpu);
    if (pin.error()) startup_error_.store(pin.error());
    ready_.count_down();
    unsigned epoch = 0;
    for (;;) {
        epoch = wait_change(epoch_, epoch);
        if (stop_) return;
        consume();
    }
}

void Pool::consume() {
    // A successful claim acquires the current callback, even if a worker
    // missed an entire epoch. Unscheduled workers never hold up a barrier.
    constexpr unsigned chunk = 16;
    unsigned claimed = 0;
    auto end = remaining_.load(std::memory_order_relaxed);
    while (end) {
        const auto first = end > chunk ? end - chunk : 0;
        if (!remaining_.compare_exchange_weak(end, first, std::memory_order_acquire,
                                               std::memory_order_relaxed)) continue;
        run_(context_, first, end);
        claimed += end - first;
        end = remaining_.load(std::memory_order_relaxed);
    }
    // The caller cannot reuse context_ until all claimed rows are complete.
    if (claimed && pending_.fetch_sub(claimed, std::memory_order_acq_rel) == claimed)
        pending_.notify_one();
}

void Pool::dispatch(std::size_t rows) {
    pending_.store(static_cast<unsigned>(rows), std::memory_order_relaxed);
    remaining_.store(static_cast<unsigned>(rows), std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    consume();
    auto left = pending_.load(std::memory_order_acquire);
    while (left) left = wait_change(pending_, left);
}
} // namespace detail
} // namespace dspark
