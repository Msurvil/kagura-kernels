#include "draft_batch/packer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace draft_batch;
using Clock = std::chrono::steady_clock;

constexpr std::size_t largest_batch = 32;
constexpr std::size_t samples = 36;
constexpr std::size_t rounds = 128;
constexpr std::size_t trials = 7;

struct Fixture {
    std::array<Request, largest_batch> requests{};
    std::array<std::uint8_t, max_slots> flags{};
};

using Workload = std::array<Fixture, samples>;

void prepare(Workload& workload) {
    static constexpr std::array<Token, max_depth> drafts{2, 13, 21, 3, 8, 55, 89, 34};
    std::uint32_t state = 0x238494dU;
    for (std::size_t s = 0; s < samples; ++s) {
        auto& fixture = workload[s];
        for (std::size_t i = 0; i < largest_batch; ++i) {
            const auto k = (s + i * 5) % (max_depth + 1);
            fixture.requests[i] = Request{static_cast<SequenceId>(100 + i),
                                          static_cast<Position>(i * 16 + s),
                                          std::span{drafts}.first(k), k != 0,
                                          static_cast<Token>(s + 1)};
        }
        for (auto& flag : fixture.flags) {
            state = state * 1664525U + 1013904223U;
            flag = static_cast<std::uint8_t>((state >> 30) != 0);
        }
    }
}

std::uint64_t measure(const Workload& workload, std::size_t count, std::size_t limit) {
    VerificationBatch batch;
    std::array<Verdict, largest_batch> out{};
    std::size_t live = 0;
    std::size_t padded = 0;
    for (const auto& fixture : workload) {
        if (batch.pack(std::span{fixture.requests}.first(count), limit) != Status::ok) {
            std::abort();
        }
        live += batch.size();
        padded += batch.padded_size();
    }

    std::uint64_t checksum = 0;
    const auto run = [&] {
        for (const auto& fixture : workload) {
            if (batch.pack(std::span{fixture.requests}.first(count), limit) != Status::ok ||
                batch.unpack_verdicts(std::span{fixture.flags}.first(batch.padded_size()), out)
                    != Status::ok) {
                std::abort();
            }
            checksum += out[count - 1].next_pos + out[0].kv_rollback_len;
        }
    };

    run();
    std::array<double, trials> elapsed{};
    for (auto& ns : elapsed) {
        const auto start = Clock::now();
        for (std::size_t round = 0; round < rounds; ++round) {
            run();
        }
        const auto end = Clock::now();
        ns = std::chrono::duration<double, std::nano>(end - start).count() / (rounds * samples);
    }
    std::ranges::sort(elapsed);
    const auto latency = elapsed[trials / 2];
    const double mean_live = static_cast<double>(live) / samples;
    const double efficiency = 100.0 * static_cast<double>(live) / static_cast<double>(padded);
    std::printf("%2zu  %-5s  %10.2f  %9.1f  %8.2f  %8.2f\n",
                count, limit == max_slots ? "full" : "cap64", mean_live, latency,
                1000.0 * mean_live / latency, efficiency);
    return checksum;
}

} // namespace

int main() {
    Workload workload{};
    ::prepare(workload);
    std::uint64_t checksum = 0;
    std::puts(" B  mode   live/batch   ns/batch  Mslots/s  pad_eff%");
    for (std::size_t count = 1; count <= largest_batch; ++count) {
        checksum += ::measure(workload, count, draft_batch::max_slots);
        checksum += ::measure(workload, count, 64);
    }
    std::printf("checksum %llu\n", static_cast<unsigned long long>(checksum));
}
