#pragma once

#include <admission/controller.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace storm {

using admission::Millis;
constexpr Millis spike_start = 500;
constexpr Millis spike_end = 1500;
constexpr Millis last_arrival = 2300;
constexpr std::uint32_t baseline = 2;
constexpr std::uint32_t spike = 3 * baseline;
constexpr std::uint32_t service_ms = 6;
constexpr std::uint32_t queue_limit = 64;
constexpr std::uint32_t page_limit = 320;

struct Metrics {
    std::uint64_t arrivals = 0;
    std::uint64_t completed = 0;
    std::uint64_t rejected = 0;
    std::uint64_t outside_spike_rejects = 0;
    std::uint64_t pauses = 0;
    std::uint32_t peak_pages = 0;
    std::uint32_t peak_queue = 0;
    Millis p99_wait = 0;
    Millis p99_latency = 0;
    Millis max_latency = 0;
    Millis recovery = 0;
    Millis max_retry = 0;
    friend bool operator==(const Metrics&, const Metrics&) = default;
};

struct Job {
    admission::Ticket ticket;
    Millis arrival;
    std::uint32_t elapsed = 0;
    bool running = false;
    bool decoded = false;
};

inline void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Overload simulation invariant failed");
    }
}

inline Millis p99(std::vector<Millis>& values) {
    std::sort(values.begin(), values.end());
    return values[(values.size() * 99 + 99) / 100 - 1];
}

inline Metrics simulate() {
    using namespace admission;
    Config c;
    c.max_concurrency = 20;
    c.max_queue_depth = queue_limit;
    c.max_kv_pages = page_limit;
    c.high_watermark = 276;
    c.low_watermark = 220;
    c.tokens_per_second = 3200;
    c.burst_tokens = 8;
    c.aging_interval_ms = 12;
    c.service_time_ms = service_ms;
    Controller ctrl(c);
    Metrics result;
    std::vector<Job> jobs;
    std::vector<Millis> waits;
    std::vector<Millis> latencies;
    bool recovered = false;
    for (Millis t = 0; t < last_arrival || !jobs.empty(); ++t) {
        storm::require(t < last_arrival + 1000);
        // Charge one millisecond only to work actually running in [t-1, t).
        for (auto& j : jobs) {
            if (j.running && ++j.elapsed == service_ms) {
                storm::require(ctrl.release(j.ticket, t));
                latencies.push_back(t - j.arrival);
                ++result.completed;
            }
        }
        std::erase_if(jobs, [](const Job& j) { return j.elapsed == service_ms; });
        ctrl.tick(t);
        for (auto& j : jobs) {
            if (!j.decoded && j.elapsed >= 2 && ctrl.inspect(j.ticket).state == State::Active) {
                storm::require(ctrl.grow(j.ticket, 4, t));
                j.decoded = true;
            }
        }

        const bool in_spike = t >= spike_start && t < spike_end;
        const auto count = in_spike ? spike : baseline;
        for (std::uint32_t i = 0; t < last_arrival && i < count; ++i) {
            const auto mix = result.arrivals++ % 7;
            const auto lane = mix < 4 ? Priority::Interactive :
                              mix < 6 ? Priority::Batch : Priority::Background;
            const auto d = ctrl.try_admit({lane, 12, 4}, t);
            if (d.outcome == Outcome::RejectedRetryAfter) {
                storm::require(d.wait_ms > 0);
                ++result.rejected;
                result.max_retry = (std::max)(result.max_retry, d.wait_ms);
                if (!in_spike) {
                    ++result.outside_spike_rejects;
                }
            } else {
                storm::require(d.outcome == Outcome::Admitted || d.outcome == Outcome::Queued);
                jobs.push_back({d.ticket, t});
            }
        }

        const auto s = ctrl.snapshot();
        std::uint32_t active = 0;
        std::uint32_t resident = 0;
        for (auto& j : jobs) {
            const auto view = ctrl.inspect(j.ticket);
            storm::require(view.state != State::Gone);
            j.running = view.state == State::Active;
            if (j.running) {
                ++active;
                resident += view.pages;
                if (j.elapsed == 0) {
                    waits.push_back(t - j.arrival);
                }
            }
        }
        storm::require(s.active_reqs == active && s.active_reqs <= c.max_concurrency);
        storm::require(s.active_pages == resident && s.peak_kv_pages <= page_limit);
        storm::require(s.reserved_output_pages + resident == 16 * active);
        storm::require(s.queued <= queue_limit && jobs.size() == active + s.queued + s.paused);
        if (t >= spike_end && !recovered && !s.queued && !s.paused) {
            recovered = true;
            result.recovery = t - spike_end;
        }
    }
    const auto final = ctrl.snapshot();
    storm::require(recovered && !latencies.empty() && waits.size() == result.completed);
    storm::require(final.admitted == result.completed && final.rejected == result.rejected);
    storm::require(final.preemptions == final.resumptions);
    result.pauses = final.preemptions;
    result.peak_pages = final.peak_kv_pages;
    result.peak_queue = final.peak_queue_depth;
    result.p99_wait = storm::p99(waits);
    result.p99_latency = storm::p99(latencies);
    result.max_latency = latencies.back();
    return result;
}

} // namespace storm
