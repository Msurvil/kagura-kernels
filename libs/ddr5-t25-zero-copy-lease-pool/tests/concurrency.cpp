// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <t25/lease_pool.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <string_view>
#include <thread>

namespace {

using pool = t25::lease_pool<std::uint64_t>;

auto scalar(std::uint64_t value) {
    auto buffer = std::make_unique<std::uint64_t[]>(1);
    buffer[0] = value;
    return buffer;
}

void drain(bool replace) {
    pool table(2);
    const auto old = table.publish(0, scalar(42), 1);
    auto a = table.try_acquire(old);
    auto b = table.try_acquire(old);
    CHECK(a && b);
    const auto* original = a.view().data();
    std::atomic<bool> done{false};
    pool::ticket next;
    std::thread writer([&] {
        if (replace) {
            next = table.replace(old, scalar(99), 1);
        } else {
            CHECK(table.evict(old));
        }
        done.store(true);
    });

    // Observe the closed gate, without relying on timing or a sleep.
    while (table.try_acquire(0)) {
        std::this_thread::yield();
    }
    CHECK(!done.load() && !table.try_acquire(old));
    CHECK(a.view().data() == original && a.view()[0] == 42);
    a.reset();
    const auto independent = table.publish(1, scalar(17), 1);
    CHECK(table.try_acquire(independent));
    CHECK(table.evict(independent));
    CHECK(!done.load() && !table.try_acquire(0));
    CHECK(b.view().data() == original && b.view()[0] == 42 && b.stamp() == old);

    std::thread last_reader([last = std::move(b)] {
        CHECK(last.view()[0] == 42);
    });
    last_reader.join();
    writer.join();
    CHECK(done.load() && !table.try_acquire(old));
    if (replace) {
        auto fresh = table.try_acquire(next);
        CHECK(fresh && fresh.view()[0] == 99);
        CHECK(next.generation() == old.generation() + 1);
    } else {
        CHECK(!table.try_acquire(0));
    }
}

void writers() {
    constexpr std::size_t rivals = 8;
    pool table(1);
    for (unsigned round = 0; round < 32; ++round) {
        const auto old = table.publish(0, scalar(0), 1);
        std::barrier start(rivals);
        std::array<std::thread, rivals> workers;
        std::atomic<unsigned> wins{0};
        std::atomic<std::size_t> winner{0};
        for (std::size_t i = 0; i < rivals; ++i) {
            workers[i] = std::thread([&, i] {
                auto data = scalar(i + 1);
                start.arrive_and_wait();
                bool won;
                if (i % 2 == 0) {
                    won = table.evict(old);
                } else {
                    won = static_cast<bool>(table.replace(old, std::move(data), 1));
                    CHECK(won != static_cast<bool>(data));
                }
                if (won) {
                    ++wins;
                    winner = i;
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        CHECK(wins == 1 && !table.try_acquire(old));
        auto current = table.try_acquire(0);
        if (winner % 2 == 0) {
            CHECK(!current);
        } else {
            CHECK(current && current.view()[0] == winner + 1);
            CHECK(current.stamp().generation() == old.generation() + 1);
        }
    }
}

std::size_t length(std::uint64_t generation) {
    return 31 + static_cast<std::size_t>(generation % 53);
}

std::uint64_t pattern(std::uint64_t generation, std::size_t index) {
    return generation * 1'000'003 + index;
}

auto row(std::uint64_t generation) {
    auto data = std::make_unique<std::uint64_t[]>(length(generation));
    for (std::size_t i = 0; i < length(generation); ++i) {
        data[i] = pattern(generation, i);
    }
    return data;
}

void stress() {
    constexpr int readers = 8;
    constexpr int rounds = 100;
    constexpr int reads_per_round = 125;
    constexpr int updates_per_round = 32;
    constexpr int operations = readers * rounds * reads_per_round;
    static_assert(operations == 100'000);

    pool table(1);
    auto current = table.publish(0, row(1), length(1));
    std::barrier phase(readers + 1);
    std::array<std::thread, readers> workers;
    std::atomic<int> successes{0};
    std::atomic<std::uint64_t> misses{0};
    for (auto& worker : workers) {
        worker = std::thread([&] {
            std::uint64_t previous = 0;
            std::uint64_t retries = 0;
            int completed = 0;
            for (int round = 0; round < rounds; ++round) {
                phase.arrive_and_wait();
                auto held = table.try_acquire(0);
                CHECK(held);
                // Start each batch with all eight readers holding this slot.
                phase.arrive_and_wait();
                for (int j = 0; j < reads_per_round; ++j) {
                    const auto ticket = held.stamp();
                    const auto generation = ticket.generation();
                    CHECK(generation >= previous && generation != 0);
                    const auto view = held.view();
                    CHECK(view.size() == length(generation));
                    if (j % 16 == 0) {
                        std::this_thread::yield();
                    }
                    for (std::size_t k = 0; k < view.size(); ++k) {
                        CHECK(view[k] == pattern(generation, k));
                    }
                    CHECK(held.stamp() == ticket);
                    held.reset();
                    ++completed;
                    previous = generation;
                    if (j + 1 < reads_per_round) {
                        held = table.try_acquire(ticket);
                        if (held) {
                            CHECK(held.stamp() == ticket);
                        }
                        while (!held) {
                            ++retries;
                            std::this_thread::yield();
                            held = table.try_acquire(0);
                        }
                    }
                }
            }
            successes += completed;
            misses += retries;
        });
    }
    for (int round = 0; round < rounds; ++round) {
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        for (int j = 0; j < updates_per_round; ++j) {
            const auto old = current;
            const auto next = old.generation() + 1;
            if (j % 4 == 0) {
                CHECK(table.evict(old));
                current = table.publish(0, row(next), length(next));
            } else {
                current = table.replace(old, row(next), length(next));
            }
            CHECK(current.generation() == next && !table.try_acquire(old));
        }
    }
    for (auto& worker : workers) {
        worker.join();
    }
    CHECK(successes == operations);
    CHECK(current.generation() == 1 + rounds * updates_per_round);
    CHECK(table.evict(current));
    std::printf("%d successful reads, %llu retries, %d updates on one slot\n",
                successes.load(), static_cast<unsigned long long>(misses.load()),
                rounds * updates_per_round);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "drain") drain(false);
    else if (name == "replacement") drain(true);
    else if (name == "writers") writers();
    else if (name == "stress_100k") stress();
    else CHECK(false);
}
