// SPDX-License-Identifier: MIT
#include <timing_wheel/timing_wheel.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Wheel = timing_wheel::TimingWheel;
using Tick = Wheel::tick_type;
using Event = std::pair<Tick, Wheel::tag_type>;
using Clock = std::chrono::steady_clock;
constexpr Tick horizon = 60'000;
constexpr std::size_t repetitions = 11;

struct WheelBatch {
    explicit WheelBatch(std::size_t n) : timers(n), handles(n) {}

    void schedule(Tick delay, std::size_t id) {
        handles[id] = timers.schedule_after(delay, id);
    }

    bool cancel(std::size_t id) { return timers.cancel(handles[id]); }

    void advance_to(Tick tick, auto emit) { timers.advance_to(tick, emit); }

    Wheel timers;
    std::vector<timing_wheel::TimerHandle> handles;
};

// Unique, dense tags allow direct indexing. Lazy cancellation leaves entries
// in the heap until their deadlines. Lexicographic ordering breaks ties by FIFO.
struct HeapBatch {
    explicit HeapBatch(std::size_t n) : live(n) {
        std::vector<Event> storage;
        storage.reserve(n);
        timers = decltype(timers)(std::greater<Event>{}, std::move(storage));
    }

    void schedule(Tick delay, std::size_t id) {
        live[id] = 1;
        timers.emplace(delay, id);
    }

    bool cancel(std::size_t id) { return std::exchange(live[id], std::uint8_t{0}) != 0; }

    void advance_to(Tick tick, auto emit) {
        while (!timers.empty() && timers.top().first <= tick) {
            const auto [deadline, id] = timers.top();
            timers.pop();
            if (cancel(static_cast<std::size_t>(id))) {
                emit(deadline, id);
            }
        }
    }

    std::vector<std::uint8_t> live;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> timers;
};

struct Workload {
    explicit Workload(std::size_t n) : delays(n), order(n) {
        std::mt19937_64 random(42);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::shuffle(order.begin(), order.end(), random);
        for (std::size_t i = 0; i < n; ++i) {
            delays[i] = random() % horizon;
            all.emplace_back(delays[i], i);
        }
        for (std::size_t i = n / 2; i < n; ++i) {
            survivors.push_back(all[order[i]]);
        }
        std::sort(all.begin(), all.end());
        std::sort(survivors.begin(), survivors.end());
    }

    std::vector<Tick> delays;
    std::vector<std::size_t> order;
    std::vector<Event> all, survivors;
};

double ns_per_op(Clock::time_point from, Clock::time_point to, std::size_t count) {
    return std::chrono::duration<double, std::nano>(to - from).count() / static_cast<double>(count);
}

using Sample = std::array<double, 4>;

template<class Batch>
Sample measure(const Workload& work) {
    const std::size_t n = work.delays.size();
    std::vector<Event> output(n);
    Sample result{};
    for (bool mixed : {false, true}) {
        Batch batch(n);
        const auto begin = Clock::now();
        for (std::size_t i = 0; i < n; ++i) {
            batch.schedule(work.delays[i], i);
        }
        const auto scheduled = Clock::now();
        if (mixed) {
            std::size_t cancelled = 0;
            for (std::size_t i = 0; i < n / 2; ++i) {
                cancelled += batch.cancel(work.order[i]);
            }
            const auto end = Clock::now();
            if (cancelled != n / 2) {
                throw std::runtime_error("cancellation failed");
            }
            result[1] = ns_per_op(scheduled, end, cancelled);
        } else {
            result[0] = ns_per_op(begin, scheduled, n);
        }

        std::size_t count = 0;
        const auto before = Clock::now();
        batch.advance_to(horizon, [&](Tick tick, Wheel::tag_type tag) {
            output[count++] = {tick, tag};
        });
        const auto after = Clock::now();
        result[mixed ? 3 : 2] = ns_per_op(before, after, n);
        const auto& expected = mixed ? work.survivors : work.all;
        if (count != expected.size() || !std::equal(expected.begin(), expected.end(), output.begin())) {
            throw std::runtime_error("incorrect callback sequence");
        }
    }
    return result;
}

using Samples = std::array<Sample, repetitions>;

void report(std::size_t n, const char* name, const Samples& samples) {
    std::cout << std::setw(8) << n << std::setw(22) << name;
    for (std::size_t column = 0; column < Sample{}.size(); ++column) {
        std::array<double, repetitions> values{};
        for (std::size_t i = 0; i < repetitions; ++i) {
            values[i] = samples[i][column];
        }
        std::sort(values.begin(), values.end());
        std::cout << std::setw(14) << values[repetitions / 2];
    }
    std::cout << '\n';
}
} // namespace

int main() {
    std::cout << "Median ns/op over " << repetitions << " runs, delays 0..59999 ticks\n"
              << "Mixed drain includes deferred work after 50% cancellation (ns/original timer)\n"
              << std::setw(8) << "active" << std::setw(22) << "scheduler"
              << std::setw(14) << "schedule" << std::setw(14) << "cancel"
              << std::setw(14) << "advance_to" << std::setw(14) << "mixed drain" << '\n'
              << std::fixed << std::setprecision(2);
    for (std::size_t n : {10'000u, 100'000u}) {
        const Workload work(n);
        Samples wheel{}, heap{};
        measure<WheelBatch>(work);
        measure<HeapBatch>(work);
        for (std::size_t i = 0; i < repetitions; ++i) {
            if (i % 2 == 0) {
                wheel[i] = measure<WheelBatch>(work);
                heap[i] = measure<HeapBatch>(work);
            } else {
                heap[i] = measure<HeapBatch>(work);
                wheel[i] = measure<WheelBatch>(work);
            }
        }
        report(n, "TimingWheel", wheel);
        report(n, "std::priority_queue", heap);
    }
}
