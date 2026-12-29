// SPDX-License-Identifier: MIT
#include <mpmc/bounded_queue.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <latch>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t total = 1'000'000;
constexpr std::size_t width = 8;

struct tag {
    std::size_t producer;
    std::size_t serial;
    std::uint64_t check;
};

std::uint64_t check_word(std::size_t producer, std::size_t serial) {
    return ~((static_cast<std::uint64_t>(producer) << 32) | serial);
}

[[noreturn]] void fail(const char* reason) {
    std::cerr << reason << '\n';
    std::abort();
}

std::size_t workers(std::string_view arg) {
    if (arg == "1") return 1;
    if (arg == "4") return 4;
    fail("expected 1 or 4 workers per side");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) return EXIT_FAILURE;
    const auto producers = workers(argv[1]);
    const auto consumers = workers(argv[2]);
    const bool mixed = std::string_view(argv[3]) == "mixed";
    if (!mixed && std::string_view(argv[3]) != "single") return EXIT_FAILURE;

    const auto to_send = total / producers;
    const auto to_receive = total / consumers;
    mpmc::bounded_queue<tag> q(256);
    std::vector<std::atomic_bool> seen(total);
    std::latch start(static_cast<std::ptrdiff_t>(producers + consumers));
    std::vector<std::thread> threads;
    for (std::size_t id = 0; id < producers; ++id) {
        threads.emplace_back([&, id] {
            std::array<tag, width> items;
            start.arrive_and_wait();
            for (std::size_t sent = 0; sent < to_send;) {
                const auto n = mixed && sent % 9 != 0 ? (std::min)(width, to_send - sent) : 1;
                for (std::size_t i = 0; i < n; ++i) {
                    items[i] = {id, sent + i, check_word(id, sent + i)};
                }
                const auto done = n == 1 ? std::size_t(q.try_push(items[0]))
                                         : q.try_push_batch(items.data(), n);
                if (!done) std::this_thread::yield();
                sent += done;
            }
        });
    }

    for (std::size_t id = 0; id < consumers; ++id) {
        threads.emplace_back([&] {
            std::array<tag, width> items;
            std::vector<std::size_t> next(producers);
            start.arrive_and_wait();
            for (std::size_t received = 0; received < to_receive;) {
                const auto n = mixed && received % 7 != 0 ? (std::min)(width, to_receive - received) : 1;
                const auto done = n == 1 ? std::size_t(q.try_pop(items[0]))
                                         : q.try_pop_batch(items.data(), n);
                if (!done) std::this_thread::yield();
                for (std::size_t i = 0; i < done; ++i) {
                    const auto& t = items[i];
                    if (t.producer >= producers || t.serial >= to_send ||
                        t.check != check_word(t.producer, t.serial)) {
                        fail("corrupt tag");
                    }
                    const auto index = t.producer * to_send + t.serial;
                    if (seen[index].exchange(true, std::memory_order_relaxed)) {
                        fail("duplicate tag");
                    }
                    // Each consumer observes an increasing subsequence from each producer.
                    if (t.serial < next[t.producer]) fail("out of order");
                    next[t.producer] = t.serial + 1;
                }
                received += done;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    if (!q.empty()) fail("items left in queue");
    for (const auto& flag : seen) {
        if (!flag.load(std::memory_order_relaxed)) fail("missing tag");
    }
    std::cout << total << " distinct tags received exactly once\n";
}
