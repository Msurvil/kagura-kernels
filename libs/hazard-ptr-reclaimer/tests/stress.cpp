// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <hazard_ptr_reclaimer/read_mostly_cell.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string_view>
#include <thread>

namespace {

constexpr unsigned readers = 4;
constexpr unsigned writers = 2;
constexpr unsigned swaps = 200'000;
std::atomic<int> live_objects{0};

struct Snapshot {
    std::uint64_t version;
    std::array<std::uint64_t, 8> weights;
    std::uint64_t checksum;

    std::uint64_t sum() const noexcept {
        auto result = version;
        for (auto value : weights) result = result * 31 + value;
        return result;
    }

    explicit Snapshot(std::uint64_t id) : version(id) {
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i] = (id + i + 1) * (i + 17);
        checksum = sum();
        live_objects.fetch_add(1, std::memory_order_relaxed);
    }
    Snapshot(const Snapshot&) = delete;
    ~Snapshot() { live_objects.fetch_sub(1, std::memory_order_relaxed); }
};

// Exercise the public raw-pointer path independently of the cell's bounded read.
template<class Domain>
void raw_swaps() {
    Domain domain(2);
    std::atomic<Snapshot*> source{new Snapshot(0)};
    std::barrier start(2);
    std::uint64_t reads = 0;
    std::thread reader([&] {
        auto thread = domain.register_thread();
        {
            typename Domain::Guard guard(thread);
            auto* first = guard.protect(source);
            start.arrive_and_wait();
            CHECK(first->version == 0 && first->sum() == first->checksum);
            ++reads;
        }
        for (;;) {
            typename Domain::Guard guard(thread);
            auto* snapshot = guard.protect(source);
            if (!snapshot) break;
            CHECK(snapshot->sum() == snapshot->checksum);
            ++reads;
        }
    });
    {
        auto writer = domain.register_thread();
        start.arrive_and_wait();
        for (unsigned i = 1; i <= swaps; ++i) {
            auto* next = i == swaps ? nullptr : new Snapshot(i);
            auto* old = source.exchange(next, std::memory_order_acq_rel);
            while (!writer.try_retire(old)) std::this_thread::yield();
        }
    }
    reader.join();
    CHECK(domain.reclaim_all());
    CHECK(live_objects == 0);
    std::cout << swaps << " raw exchanges, " << reads << " checked reads, live_objects=0\n";
}

template<class Domain>
void run() {
    Domain domain(readers + writers);
    std::array<std::uint64_t, readers> counts{};
    std::atomic<unsigned> done{0};
    std::barrier start(readers + writers);
    std::array<std::thread, readers + writers> workers;
    {
        hpr::ReadMostlyCell<Snapshot, Domain> cell(domain, std::make_unique<Snapshot>(0));
        for (unsigned i = 0; i < readers; ++i) {
            workers[i] = std::thread([&, i] {
                auto thread = domain.register_thread();
                std::uint64_t reads = 0;
                start.arrive_and_wait();
                do {
                    const auto view = cell.read(thread);
                    CHECK(view->version <= writers * swaps);
                    CHECK(view->sum() == view->checksum);
                    ++reads;
                } while (done.load(std::memory_order_acquire) != writers);
                counts[i] = reads;
            });
        }
        for (unsigned i = 0; i < writers; ++i) {
            workers[readers + i] = std::thread([&, i] {
                auto thread = domain.register_thread();
                start.arrive_and_wait();
                for (unsigned j = 1; j <= swaps; ++j) {
                    auto next = std::make_unique<Snapshot>(i * swaps + j);
                    while (!cell.try_store(thread, next)) std::this_thread::yield();
                    CHECK(!next);
                }
                done.fetch_add(1, std::memory_order_release);
            });
        }
        for (auto& worker : workers) worker.join();
        auto thread = domain.register_thread();
        auto last = cell.read(thread);
        CHECK(last->version == swaps || last->version == writers * swaps);
        CHECK(last->sum() == last->checksum);
    }
    CHECK(domain.reclaim_all());
    CHECK(live_objects == 0);
    std::uint64_t total = 0;
    for (auto count : counts) {
        CHECK(count > 0);
        total += count;
    }
    std::cout << writers * swaps << " swaps, " << total
              << " checked reads, live_objects=" << live_objects.load() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view mode(argv[1]);
    if (mode == "hp") run<hpr::HazardDomain>();
    else if (mode == "ebr") run<hpr::EpochDomain>();
    else if (mode == "raw_hp") raw_swaps<hpr::HazardDomain>();
    else if (mode == "raw_ebr") raw_swaps<hpr::EpochDomain>();
    else CHECK(false);
}
