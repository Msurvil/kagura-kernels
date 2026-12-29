#include <cancel_gen/mock.hpp>

#include "../support/fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {
using namespace cancel_gen;
using Clock = std::chrono::steady_clock;
using Samples = std::vector<std::int64_t>;

void require(bool ok) {
    if (!ok) {
        std::fputs("churn invariant violated\n", stderr);
        std::abort();
    }
}

std::int64_t ns(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

void latency(const char* label, Samples& samples) {
    std::sort(samples.begin(), samples.end());
    const auto n = samples.size();
    std::printf("  %s p50=%lld ns p99=%lld ns max=%lld ns\n", label,
                static_cast<long long>(samples[n / 2]),
                static_cast<long long>(samples[n * 99 / 100]),
                static_cast<long long>(samples.back()));
}

void report(const char* label, Statistics s, std::uint32_t capacity, std::uint64_t stale_bytes,
            Clock::duration elapsed, Samples& advances) {
    require(s.available == capacity && !s.quarantined && !s.ready && !s.queued && !s.in_flight);
    require(s.submitted == s.completed_useful + s.canceled_in_flight +
            s.canceled_before_start + s.late_completions_discarded);
    require(!s.failed && !s.cancel_errors && s.wasted_bytes_saved <= stale_bytes);
    const double seconds = std::chrono::duration<double>(elapsed).count();
    std::printf("%s submitted=%llu throughput=%.0f requests/s stale_saved=%.3f%%\n",
                label, static_cast<unsigned long long>(s.submitted), static_cast<double>(s.submitted) / seconds,
                100.0 * static_cast<double>(s.wasted_bytes_saved) / static_cast<double>(stale_bytes));
    std::printf("  before=%llu aborted=%llu late=%llu useful=%llu free=%u/%u\n",
                static_cast<unsigned long long>(s.canceled_before_start),
                static_cast<unsigned long long>(s.canceled_in_flight),
                static_cast<unsigned long long>(s.late_completions_discarded),
                static_cast<unsigned long long>(s.completed_useful), s.available, capacity);
    latency("advance", advances);
}

void deterministic(const support::File& file) {
    constexpr std::uint32_t rounds = 20000, batch = 32, bytes = 4096;
    Mock mock({batch, bytes}, file.data);
    auto& io = mock.io;
    Samples advances(rounds), responses(rounds);
    std::array<Ticket, batch> tickets{};
    std::array<std::byte, bytes> buffer{};
    Completion out;
    const auto begin = Clock::now();
    for (std::uint32_t gen = 0; gen < rounds; ++gen) {
        for (std::uint32_t i = 0; i < batch; ++i) {
            if (i == 28) mock.dispatch(); // Four queued, 28 issued.
            require(io.submit({i, gen, i * bytes, bytes}, &tickets[i]) == Submit::accepted);
        }
        require(mock.post(tickets[0])); // Completion already posted at cancel time.
        const auto start = Clock::now();
        require(io.advance_generation(gen + 1));
        const auto returned = Clock::now();
        mock.dispatch();
        responses[gen] = ns(start, Clock::now());
        advances[gen] = ns(start, returned);
        require(io.statistics().quarantined == 28);

        // Reuse a queued slot while all 28 issued requests remain pinned.
        Ticket live;
        require(io.submit({99, gen + 1, 0, bytes}, &live) == Submit::accepted);
        mock.dispatch();
        require(!mock.post(tickets[28]));
        for (unsigned i = 27; i > 0; --i) {
            const auto outcome = i < 4 ? Mock::Outcome::success : Mock::Outcome::automatic;
            require(mock.post(tickets[i], outcome, i >= 24 ? bytes / 4 : 0));
        }
        require(!mock.post(tickets[12]));
        require(mock.post(live) && mock.drain() == 29);
        require(io.try_receive(buffer, out) == Receive::ready && out.ticket == live);
        require(!out.error && out.bytes == bytes &&
                std::equal(buffer.begin(), buffer.end(), file.data.begin()));
    }
    const auto elapsed = Clock::now() - begin;
    const auto stats = io.statistics();
    require(stats.cancel_not_found == rounds && stats.canceled_in_flight == rounds * 24);
    require(stats.wasted_bytes_saved == std::uint64_t{rounds} * 27 * bytes);
    report("mock", stats, batch, std::uint64_t{rounds} * batch * bytes, elapsed, advances);
    latency("advance through cancellation dispatch", responses);
}

void native(const support::File& file) {
    constexpr std::uint32_t rounds = 5000, batch = 16, capacity = 64, bytes = 65536;
    Prefetcher io({capacity, bytes}, file.path);
    Samples advances(rounds);
    const auto begin = Clock::now();
    const auto deadline = begin + std::chrono::seconds(60);
    for (std::uint32_t gen = 0; gen < rounds; ++gen) {
        for (std::uint32_t i = 0; i < batch; ++i) {
            const Request r{i, gen, ((gen + i) % 8) * bytes, bytes};
            for (;;) {
                const auto status = io.submit(r);
                if (status == Submit::accepted) break;
                require(status == Submit::full && Clock::now() < deadline);
                std::this_thread::yield();
            }
        }
        const auto start = Clock::now();
        require(io.advance_generation(gen + 1));
        advances[gen] = ns(start, Clock::now());
    }
    while (io.statistics().available != capacity) {
        require(Clock::now() < deadline);
        std::this_thread::yield();
    }
    const auto elapsed = Clock::now() - begin;
    const auto stats = io.statistics();
    require(stats.submitted == rounds * batch);
    report("file", stats, capacity, std::uint64_t{rounds} * batch * bytes, elapsed, advances);
}

} // namespace

int main() {
    support::File file;
    deterministic(file);
    native(file);
}
