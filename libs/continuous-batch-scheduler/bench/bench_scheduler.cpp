// SPDX-License-Identifier: MIT
#include <continuous_batch_scheduler/scheduler.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace cbs;

void submit(Scheduler& scheduler, Request r) {
    if (scheduler.submit(r) != Admission::accepted)
        throw std::runtime_error("unexpected benchmark admission failure");
}

double percentile(std::vector<double>& values, std::size_t pct) {
    std::sort(values.begin(), values.end());
    return values.at((values.size() * pct + 99) / 100 - 1);
}

double average(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

void latency(std::uint32_t n, bool mixed) {
    using Clock = std::chrono::steady_clock;
    constexpr unsigned warmup = 128;
    constexpr unsigned samples = 2048;
    const auto slots = mixed ? n / 2 : n;
    Scheduler s({n * 256, 16, mixed ? n * 2 : n, slots});
    RequestId next_id = 0;
    std::mt19937 rng(42);
    auto replenish = [&] {
        while (s.size() < n) {
            const auto prompt = mixed ? 8u + static_cast<unsigned>(rng() % 248) : 1u;
            const auto output = mixed ? 8u + static_cast<unsigned>(rng() % 24) : 4095u;
            submit(s, {next_id++, 0, prompt, output, 0, s.now()});
        }
    };
    replenish();
    std::vector<double> times;
    times.reserve(samples);
    std::uint64_t resident = 0;
    for (unsigned i = 0; i < warmup + samples; ++i) {
        const auto start = Clock::now();
        const auto& batch = s.plan_step();
        const auto stop = Clock::now();
        if (i >= warmup) {
            if (!mixed && batch.decode_entries.size() != n)
                throw std::runtime_error("unexpected decode batch size");
            resident += s.active_seqs();
            times.push_back(std::chrono::duration<double, std::nano>(stop - start).count());
        }
        s.complete_step();
        replenish();
    }
    if (!s.verify_invariants()) throw std::runtime_error("invalid planner state");
    const auto median = percentile(times, 50);
    std::cout << (mixed ? "mixed " : "decode") << std::setw(7) << n
              << std::setprecision(1) << std::setw(10) << static_cast<double>(resident) / samples
              << std::setprecision(0) << std::setw(13) << median
              << std::setprecision(3) << std::setw(13) << median / 1000
              << std::setw(13) << percentile(times, 95) / 1000 << '\n';
}

struct Job {
    std::uint64_t arrival_us;
    std::uint32_t prompt;
    std::uint32_t output;
    std::uint64_t last_us = 0;
};

std::vector<Job> trace() {
    std::vector<Job> jobs;
    for (unsigned i = 0; i < 512; ++i) {
        const auto prompt = i % 8 == 7 ? 1024u : 16u * (1u + i % 4);
        jobs.push_back({i * 250u, prompt, 24u + (i * 13u) % 33u});
    }
    return jobs;
}

// The FCFS driver holds back the queue head until its whole prompt fits alongside
// all resident decodes. Both policies use the same clock, hardware model and trace.
void serving(bool chunked) {
    constexpr unsigned slots = 64;
    const unsigned budget = chunked ? 128u : 1024u + slots;
    Scheduler s({slots * 68, 16, budget, slots});
    auto jobs = trace();
    std::size_t next = 0;
    std::uint64_t now_us = 0;
    std::vector<double> ttft;
    std::vector<double> itl;
    while (next < jobs.size() || s.size()) {
        if (!s.size()) now_us = std::max(now_us, jobs[next].arrival_us);
        auto room = budget - s.active_seqs();
        while (next < jobs.size() && jobs[next].arrival_us <= now_us) {
            const Job& job = jobs[next];
            if (!chunked) {
                if (s.size() == slots || job.prompt > room) break;
                room -= job.prompt;
            }
            submit(s, {next, 0, job.prompt, job.output, 0, s.now()});
            ++next;
        }
        const auto& b = s.plan_step();
        now_us += 50 + b.decode_entries.size();
        for (const auto& chunk : b.prefill_chunks) {
            if (!chunked && chunk.token_count != jobs.at(chunk.req_id).prompt)
                throw std::runtime_error("FCFS split a prompt");
            now_us += chunk.token_count;
        }
        for (const auto& d : b.decode_entries) {
            auto& job = jobs.at(d.req_id);
            if (!job.last_us)
                ttft.push_back(static_cast<double>(now_us - job.arrival_us));
            else
                itl.push_back(static_cast<double>(now_us - job.last_us));
            job.last_us = now_us;
        }
        s.complete_step();
    }
    const auto& t = s.telemetry();
    if (t.completed_requests != jobs.size() || t.preemptions || !s.verify_invariants() ||
        ttft.size() != jobs.size() || ttft.size() + itl.size() != t.decode_tokens)
        throw std::runtime_error("incomplete serving benchmark");
    std::cout << (chunked ? "Chunked" : "FCFS   ") << std::setprecision(2)
              << std::setw(14) << average(ttft) / 1000
              << std::setw(14) << average(itl)
              << std::setw(14) << percentile(itl, 99)
              << std::setw(14) << static_cast<double>(t.decode_tokens) * 1e6 /
                                  static_cast<double>(now_us) << '\n';
}
} // namespace

int main() {
    std::cout << std::fixed << "plan_step only, 128 warmups and 2048 samples per row\n"
              << "load    total    active       p50 ns       p50 us       p95 us\n";
    for (auto n : {64u, 256u, 1024u}) {
        latency(n, false);
        latency(n, true);
    }
    std::cout << "\nSimulated service, 512 arrivals, 50 us/step + 1 us/token\n"
              << "policy   mean TTFT ms   mean ITL us    p99 ITL us  output tok/s\n";
    serving(false);
    serving(true);
}
