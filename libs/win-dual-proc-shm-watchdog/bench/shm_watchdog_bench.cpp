#include "../support/worker.hpp"
#include "../support/name.hpp"
#include "shmipc/endpoint.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace bench {

using Clock = std::chrono::steady_clock;
using shmipc::Endpoint;
using shmipc::Status;
using Ping = std::array<std::uint64_t, 4>;
using Block = std::array<std::uint64_t, shmipc::RequestRing::payload_bytes / 8>;

constexpr std::size_t warmup = 10000;
constexpr std::size_t samples = 100000;
constexpr std::size_t rounds = warmup + samples;
constexpr std::size_t blocks = 1000000;

void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("Transfer or payload validation failed");
    }
}

template<class Packet>
void send_packet(Endpoint& ep, const Packet& data) {
    bench::check(ep.send(std::as_bytes(std::span(data))) == Status::Ok);
}

template<class Packet>
void read_packet(Endpoint& ep, Packet& data, std::size_t expected) {
    shmipc::MessageInfo info;
    bench::check(ep.receive(std::as_writable_bytes(std::span(data)), info) == Status::Ok);
    bench::check(info.size == sizeof(data) && info.sequence == expected);
}

void worker(const char* name) {
    Endpoint child(name, shmipc::Role::Child);
    Ping packet{};
    for (std::size_t i = 1; i <= rounds; ++i) {
        bench::read_packet(child, packet, i);
        bench::send_packet(child, packet);
    }
    Block block{};
    for (std::size_t i = 1; i <= blocks; ++i) {
        bench::read_packet(child, block, rounds + i);
        bench::check(block.front() == i && block.back() == blocks - i);
    }
    bench::check(child.send({}) == Status::Ok);
}

void measure(const char* executable) {
    const auto name = support::unique_name();
    Endpoint parent(name, shmipc::Role::Parent);
    support::Worker peer(executable, "worker", name);
    std::vector<std::int64_t> latency(samples);
    bench::check(parent.wait_ready() == Status::Ok);
    for (std::size_t i = 1; i <= rounds; ++i) {
        const Ping ping{i, i + 1, i + 2, i + 3};
        Ping echo{};
        const auto start = Clock::now();
        bench::send_packet(parent, ping);
        bench::read_packet(parent, echo, i);
        const auto elapsed = Clock::now() - start;
        bench::check(echo == ping);
        if (i > warmup) {
            latency[i - warmup - 1] =
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        }
    }
    Block block{};
    const auto start = Clock::now();
    for (std::size_t i = 1; i <= blocks; ++i) {
        block.front() = i;
        block.back() = blocks - i;
        bench::send_packet(parent, block);
    }
    shmipc::MessageInfo ack{};
    bench::check(parent.receive({}, ack) == Status::Ok && ack.sequence == rounds + 1);
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    bench::check(peer.join() == 0);

    std::sort(latency.begin(), latency.end());
    std::printf("RTT %zu bytes, %zu warmup, %zu samples, p50 %lld ns, p99 %lld ns\n",
                sizeof(Ping), warmup, samples, static_cast<long long>(latency[samples / 2 - 1]),
                static_cast<long long>(latency[samples * 99 / 100 - 1]));
    std::printf("One-way %zu x %zu bytes in %.6f s, %.2f MB/s\n", blocks, sizeof(Block),
                elapsed, static_cast<double>(blocks * sizeof(Block)) / 1e6 / elapsed);
}

} // namespace bench

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "worker") {
            bench::worker(argv[2]);
        } else if (argc == 1) {
            bench::measure(argv[0]);
        } else {
            return 2;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
