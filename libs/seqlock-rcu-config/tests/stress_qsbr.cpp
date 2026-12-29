// SPDX-License-Identifier: MIT
#include <seqlock_rcu/qsbr.hpp>

#include "check.hpp"
#include "snapshot.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <iostream>
#include <memory>
#include <thread>

struct Config {
    static inline std::atomic<int> live_objects{0};
    static inline std::atomic<int> destroyed{0};
    const Snapshot data;

    explicit Config(std::uint64_t version) : data(Snapshot::make(version)) {
        live_objects.fetch_add(1, std::memory_order_relaxed);
    }
    Config(const Config&) = delete;
    ~Config() {
        live_objects.fetch_sub(1, std::memory_order_relaxed);
        destroyed.fetch_add(1, std::memory_order_relaxed);
    }
};

int main() {
    constexpr std::size_t readers = 4;
    constexpr int swaps = 100'000;
    constexpr int pinned_swaps = 32;
    seqlock_rcu::QsbrDomain domain(readers);
    std::array<std::uint64_t, readers> counts{};
    {
        seqlock_rcu::RcuBox<Config> box(domain, std::make_unique<Config>(0));
        std::atomic<bool> done{false};
        std::barrier phase(readers + 1);
        std::array<std::jthread, readers> threads;
        for (std::size_t i = 0; i < readers; ++i) {
            threads[i] = std::jthread([&, i] {
                std::uint64_t previous = 0;
                std::uint64_t checked = 0;
                auto verify = [&](const Config* snapshot) {
                    const auto version = snapshot->data.version;
                    CHECK(previous <= version && version <= swaps);
                    CHECK(snapshot->data == Snapshot::make(version));
                    previous = version;
                    ++checked;
                };

                {
                    auto reader = domain.register_thread();
                    const auto* held = box.read(reader);
                    phase.arrive_and_wait();
                    phase.arrive_and_wait();
                    verify(held);
                    CHECK(previous == 0);
                    reader.quiescent_state();
                }

                // Race registration and slot reuse against publication and scans.
                do {
                    auto reader = domain.register_thread();
                    for (int j = 0; j < 128; ++j) {
                        const auto* borrowed = box.read(reader);
                        if (j == 0) {
                            std::this_thread::yield();
                        }
                        verify(borrowed);
                        reader.quiescent_state();
                    }
                } while (!done.load(std::memory_order_acquire));
                auto reader = domain.register_thread();
                verify(box.read(reader));
                CHECK(previous == swaps);
                counts[i] = checked;
            });
        }

        phase.arrive_and_wait();
        for (int i = 1; i <= swaps; ++i) {
            box.update(std::make_unique<Config>(i));
            if (i == pinned_swaps) {
                CHECK(domain.pending() == pinned_swaps && Config::destroyed == 0);
                phase.arrive_and_wait();
            }
            CHECK(Config::live_objects == static_cast<int>(domain.pending()) + 1);
        }
        done.store(true, std::memory_order_release);
        for (auto& thread : threads) {
            thread.join();
        }
        const auto remaining = domain.pending();
        CHECK(domain.collect() == remaining && domain.pending() == 0);
        CHECK(Config::live_objects == 1 && Config::destroyed == swaps);
    }
    CHECK(Config::destroyed == swaps + 1 && Config::live_objects == 0);
    std::uint64_t total = 0;
    for (const auto count : counts) {
        total += count;
    }
    std::cout << swaps << " swaps, " << total << " consistent snapshots, "
              << Config::destroyed << " destroyed, " << Config::live_objects << " live\n";
}
