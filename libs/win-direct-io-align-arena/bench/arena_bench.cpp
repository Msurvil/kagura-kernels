#include "direct_io/direct_slice_planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <random>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using direct_io::AlignedIoArena;
using direct_io::DirectSlicePlanner;

constexpr std::size_t workers = 4;
constexpr std::size_t samples = 16384;
constexpr std::size_t operations = samples * 8;
constexpr std::size_t trials = 3;
static_assert(operations % (workers * samples) == 0);

struct Request {
    std::uint64_t offset;
    std::uint64_t length;
};

struct Workload {
    std::vector<Request> requests;
    std::uint64_t payload = 0;
    std::uint64_t raw = 0;
    std::uint64_t checksum = 0;
    std::size_t rejected = 0;
};

Workload generate(std::size_t block, std::size_t sector) {
    Workload work;
    work.requests.reserve(samples);
    std::mt19937_64 random(0x41ee);
    while (work.requests.size() < samples) {
        const Request request{random() % (1ULL << 36), 1 + random() % block};
        const auto plan = DirectSlicePlanner::plan(request.offset, request.length, sector);
        if (!plan || plan.aligned_length > block) {
            ++work.rejected;
            continue;
        }
        work.requests.push_back(request);
        work.payload += request.length;
        work.raw += plan.aligned_length;
        work.checksum += plan.aligned_length + plan.head_pad + request.length;
    }
    return work;
}

void run(AlignedIoArena& arena, const Workload& work, std::size_t sector,
         std::size_t count, std::size_t first) {
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& request = work.requests[(i + first) % samples];
        auto view = DirectSlicePlanner::try_acquire(arena, request.offset, request.length, sector);
        if (!view || !view.payload_ptr()) {
            std::abort();
        }
        checksum += view.raw_len() + view.head_pad() + view.payload_len();
    }
    if (checksum != work.checksum * (count / samples)) {
        std::abort();
    }
}

double throughput(AlignedIoArena& arena, const Workload& work, std::size_t sector) {
    std::latch ready(workers);
    std::latch start(1);
    std::latch finished(workers);
    std::array<std::thread, workers> threads;
    for (std::size_t id = 0; id < workers; ++id) {
        threads[id] = std::thread([&, id] {
            ready.count_down();
            start.wait();
            run(arena, work, sector, operations / workers, id * samples / workers);
            finished.count_down();
        });
    }
    ready.wait();
    const auto begin = Clock::now();
    start.count_down();
    finished.wait();
    const auto elapsed = Clock::now() - begin;
    for (auto& thread : threads) {
        thread.join();
    }
    return operations / std::chrono::duration<double>(elapsed).count();
}

double percent(std::uint64_t numerator, std::uint64_t denominator) {
    return 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator);
}

void measure(std::size_t block, std::size_t sector) {
    const auto work = generate(block, sector);
    AlignedIoArena arena(block, workers);
    run(arena, work, sector, samples, 0);
    std::array<double, trials> latency{};
    std::array<double, trials> rate{};
    for (std::size_t trial = 0; trial < trials; ++trial) {
        const auto begin = Clock::now();
        run(arena, work, sector, operations, 0);
        const auto elapsed = Clock::now() - begin;
        latency[trial] = std::chrono::duration<double, std::nano>(elapsed).count() / operations;
        rate[trial] = throughput(arena, work, sector);
        if (arena.available() != workers) {
            std::abort();
        }
    }
    std::sort(latency.begin(), latency.end());
    std::sort(rate.begin(), rate.end());
    std::printf("%9zu %8zu %10.1f %13.0f %11.2f %13.2f %10.2f\n",
                block / 1024, sector, latency[trials / 2], rate[trials / 2],
                percent(work.payload, work.raw), percent(work.payload, block * samples),
                percent(work.rejected, samples + work.rejected));
}

} // namespace

int main() {
    std::printf("Seed 0x41ee, %zu accepted requests, %zu operations per trial, median of %zu\n",
                samples, operations, trials);
    std::puts("Block KiB Sector B   1T ns/op      4T ops/s  Payload/IO Payload/block   Rejected");
    for (auto block : {4096u, 65536u, 524288u, 2097152u}) {
        for (auto sector : {512u, 4096u}) {
            measure(block, sector);
        }
    }
}
