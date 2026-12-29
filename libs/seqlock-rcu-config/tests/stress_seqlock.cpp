// SPDX-License-Identifier: MIT
#include <seqlock_rcu/seqlock.hpp>

#include "check.hpp"
#include "snapshot.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <iostream>
#include <thread>

int main() {
    constexpr std::size_t readers = 4;
    constexpr std::uint64_t writes = 500'000;
    seqlock_rcu::SeqLock<Snapshot> lock(Snapshot::make(0));
    std::barrier phase(readers + 1);
    std::atomic<bool> done{false};
    std::array<std::uint64_t, readers> counts{};
    std::array<std::jthread, readers> threads;
    for (std::size_t i = 0; i < readers; ++i) {
        threads[i] = std::jthread([&, i] {
            std::uint64_t previous = 0;
            std::uint64_t checked = 0;
            auto verify = [&](const Snapshot& sample) {
                CHECK(previous <= sample.version && sample.version <= writes);
                CHECK(sample.checksum == sample.compute_checksum());
                CHECK(sample == Snapshot::make(sample.version));
                previous = sample.version;
                ++checked;
            };

            verify(lock.read());
            phase.arrive_and_wait();
            const auto sentinel = Snapshot::make(writes + 1);
            bool halfway = false;
            do {
                auto sample = sentinel;
                if (lock.try_read(sample)) {
                    verify(sample);
                } else {
                    CHECK(sample == sentinel);
                }
                verify(lock.read());
                if (!halfway && previous >= writes / 2) {
                    halfway = true;
                    phase.arrive_and_wait();
                }
            } while (!done.load(std::memory_order_acquire));
            verify(lock.read());
            CHECK(previous == writes);
            counts[i] = checked;
        });
    }

    phase.arrive_and_wait();
    for (std::uint64_t i = 1; i <= writes; ++i) {
        lock.write(Snapshot::make(i));
        if (i == writes / 2) {
            phase.arrive_and_wait();
        }
    }
    done.store(true, std::memory_order_release);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < readers; ++i) {
        threads[i].join();
        total += counts[i];
    }
    std::cout << writes << " updates, " << total << " consistent snapshots\n";
}
