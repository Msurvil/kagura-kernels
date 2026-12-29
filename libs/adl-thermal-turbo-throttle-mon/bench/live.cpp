// SPDX-License-Identifier: MIT
#include "workload.hpp"

#include <adl/thermal.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

int run_live() {
    using namespace adl::thermal;
    using Clock = std::chrono::steady_clock;
    const auto kernel = workload::available().back();
    const unsigned capacity = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    std::vector<std::uint32_t> options;
    for (unsigned n = capacity; n > 0; ) {
        options.push_back(n);
        if (capacity > 4 && options.size() == 3) {
            break;
        }
        n -= capacity > 4 ? 2u : 1u;
    }
    std::reverse(options.begin(), options.end());
    Controller controller(options, capacity);

    constexpr std::size_t elements = 64u * 1024 * 1024;
    std::vector<std::uint8_t> a(elements);
    std::vector<std::int8_t> b(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<std::uint8_t>(i * 13 + 137);
        b[i] = static_cast<std::int8_t>(i * 57 + 11);
    }
    const auto expected = workload::scalar(a.data(), b.data(), elements);

    // All shared round state is protected by the mutex. Workers above the
    // active count sleep, and only the coordinator touches the controller.
    std::mutex mutex;
    std::condition_variable_any start;
    std::condition_variable done;
    unsigned generation = 0;
    unsigned active = 0;
    unsigned remaining = 0;
    std::uint32_t sum = 0;
    std::vector<std::jthread> pool;
    for (unsigned id = 0; id < capacity; ++id) {
        pool.emplace_back([&, id](std::stop_token stop) {
            unsigned seen = 0;
            std::unique_lock lock(mutex);
            while (start.wait(lock, stop, [&] { return seen != generation && id < active; })) {
                seen = generation;
                const auto first = elements * id / active;
                const auto last = elements * (id + 1) / active;
                lock.unlock();
                const auto part = kernel.run(a.data() + first, b.data() + first, last - first);
                lock.lock();
                sum += part;
                if (--remaining == 0) {
                    done.notify_one();
                }
            }
        });
    }

    std::printf("%s, 128 MiB/round, up to %u workers\n", kernel.name, capacity);
    for (unsigned i = 0; i < 128; ++i) {
        std::unique_lock lock(mutex);
        active = remaining = controller.workers();
        sum = 0;
        ++generation;
        const auto then = Clock::now();
        start.notify_all();
        done.wait(lock, [&] { return remaining == 0; });
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - then);
        if (sum != expected || ns.count() <= 0) {
            std::fprintf(stderr, "Invalid workload measurement at round %u\n", i);
            return 1;
        }
        const auto event = controller.observe({active, 2 * elements, static_cast<std::uint64_t>(ns.count())});
        if (event == Event::committed) {
            std::printf("Round %u committed %u workers\n", i + 1, controller.best_workers());
        }
    }
    for (const auto n : options) {
        const auto& metrics = *controller.metrics(n);
        if (metrics.samples) {
            std::printf("%2u workers  %3llu samples  %6.2f GB/s EWMA\n", n,
                        static_cast<unsigned long long>(metrics.samples), metrics.ewma_gb_s);
        }
    }
    std::printf("Final committed count %u\n", controller.best_workers());
    return 0;
}
