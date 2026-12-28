// SPDX-License-Identifier: MIT
#include "win_shm_ring/shm_ring.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

using namespace win_shm_ring;

namespace {
using Clock = std::chrono::steady_clock;
using Buffer = std::vector<std::byte>;
constexpr std::uint32_t capacity = 1024;
constexpr std::size_t warmup = 10'000;
constexpr std::size_t messages = 1'000'000;
constexpr std::size_t samples = 100'000;

void send(ShmRingProducer& producer, const Buffer& data) {
    for (;;) {
        const auto result = producer.try_push(data);
        if (result) {
            return;
        }
        if (result.status != Status::full) {
            std::abort();
        }
    }
}

void receive(ShmRingConsumer& consumer, Buffer& data) {
    for (;;) {
        const auto result = consumer.try_pop(data);
        if (result) {
            return;
        }
        if (result.status != Status::empty) {
            std::abort();
        }
    }
}

double throughput(std::uint32_t size) {
    auto ring = ShmRegion::anonymous({capacity, size});
    Buffer source(size, std::byte{0xa5}), destination(size);
    Clock::time_point start;
    std::barrier gate(2, [&]() noexcept { start = Clock::now(); });
    std::thread writer([&] {
        ShmRingProducer producer(ring);
        for (std::size_t i = 0; i < warmup; ++i) {
            send(producer, source);
        }
        gate.arrive_and_wait();
        for (std::size_t i = 0; i < messages; ++i) {
            send(producer, source);
        }
    });
    ShmRingConsumer consumer(ring);
    for (std::size_t i = 0; i < warmup; ++i) {
        receive(consumer, destination);
    }
    gate.arrive_and_wait();
    for (std::size_t i = 0; i < messages; ++i) {
        receive(consumer, destination);
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - start);
    writer.join();
    if (destination != source) {
        std::abort();
    }
    return messages / elapsed.count();
}

struct Percentiles {
    double p50, p95, p99;
};

Percentiles half_rtt(std::uint32_t size) {
    auto requests = ShmRegion::anonymous({capacity, size});
    auto replies = ShmRegion::anonymous({capacity, size});
    Buffer request(size, std::byte{0x5a}), reply(size), echo(size);
    std::vector<double> times(samples);
    std::thread peer([&] {
        ShmRingConsumer input(requests);
        ShmRingProducer output(replies);
        for (std::size_t i = 0; i < warmup + samples; ++i) {
            receive(input, echo);
            send(output, echo);
        }
    });
    ShmRingProducer output(requests);
    ShmRingConsumer input(replies);
    for (std::size_t i = 0; i < warmup; ++i) {
        send(output, request);
        receive(input, reply);
    }
    for (auto& sample : times) {
        const auto start = Clock::now();
        send(output, request);
        receive(input, reply);
        const auto rtt = Clock::now() - start;
        sample = std::chrono::duration<double, std::nano>(rtt).count() / 2.0;
    }
    peer.join();
    if (request != reply) {
        std::abort();
    }
    std::sort(times.begin(), times.end());
    return {times[samples / 2 - 1], times[samples * 95 / 100 - 1], times[samples * 99 / 100 - 1]};
}
} // namespace

int main() {
    std::cout << "Two threads, fixed slots, " << capacity << " slots/ring, " << warmup
              << " warmups, " << messages << " one-way messages, " << samples << " RTTs\n"
              << "    Bytes    M msgs/s        GB/s   p50 (ns)   p95 (ns)   p99 (ns)  [half RTT]\n";
    for (const auto size : {64U, 256U, 4096U}) {
        const double rate = throughput(size);
        const auto latency = half_rtt(size);
        std::cout << std::fixed << std::setw(9) << size << std::setprecision(2)
                  << std::setw(12) << rate / 1e6 << std::setw(12) << rate * size / 1e9
                  << std::setprecision(1) << std::setw(11) << latency.p50
                  << std::setw(11) << latency.p95 << std::setw(11) << latency.p99 << '\n';
    }
}
