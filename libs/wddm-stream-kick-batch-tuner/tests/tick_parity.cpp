#include "wddm/simulator.hpp"

#include <algorithm>
#include <random>

using namespace wddm;

namespace {

// Slow reference. Tick one nanosecond at a time, reducing the driver's
// remaining service and expiring the pending buffer before processing host work.
Simulation tick(Plan plan, const Model& m, std::span<const Nanoseconds> work,
                std::span<KernelEvent> events) {
    Simulation s;
    Nanoseconds clock = 0, backlog = 0, age = 0;
    std::size_t released = 0, queued = 0;
    const auto release = [&] {
        if (released == queued) return;
        backlog += m.dispatch_ns;
        ++s.dispatches;
        while (released < queued) {
            auto& e = events[released++];
            e.release_ns = clock;
            e.ready_ns = clock + backlog + m.transit_ns;
        }
        age = 0;
    };
    const auto wait = [&](Nanoseconds cost) {
        for (Nanoseconds n = 0; n < cost; ++n) {
            ++clock;
            if (backlog) --backlog;
            if (released != queued && ++age == m.timeout_ns) release();
        }
    };
    for (std::size_t i = 1; i <= work.size(); ++i) {
        const bool boundary = i % plan.interval == 0 || i == work.size();
        if (plan.mode == Mode::graph) {
            wait(m.graph_node_ns);
            if (boundary) {
                wait(m.graph_launch_ns);
                queued = i;
            }
        } else {
            wait(m.launch_ns);
            ++queued;
            if (queued - released == m.buffer_capacity) release();
            if (boundary) wait(m.query_ns);
        }
        if (boundary) {
            ++s.batches;
            release();
        }
    }
    s.time.submit_ns = clock;
    Nanoseconds device = 0;
    for (std::size_t i = 0; i < work.size(); ++i) {
        auto& e = events[i];
        Nanoseconds gap = 0;
        while (device < e.ready_ns) {
            ++device;
            ++gap;
        }
        if (i == 0) s.first_start_ns = device;
        else s.time.gpu.max_gap_ns = std::max(gap, s.time.gpu.max_gap_ns);
        e.start_ns = device;
        device += work[i];
        s.time.gpu.busy_ns += work[i];
        e.finish_ns = device;
    }
    s.last_finish_ns = device;
    s.time.gpu.idle_ns = device - s.first_start_ns - s.time.gpu.busy_ns;
    const auto recorded = clock + m.record_ns;
    const auto visible = std::max(device, recorded) + m.visibility_ns;
    clock = recorded;
    do {
        if (s.time.polls) clock += m.poll_pause_ns;
        ++s.time.polls;
        clock += m.poll_ns;
    } while (clock < visible);
    s.time.wall_ns = clock;
    s.time.polling_ns = clock - recorded;
    return s;
}

} // namespace

void tick_parity() {
    std::mt19937 rng(8675309);
    const auto draw = [&](unsigned bound) { return rng() % bound; };
    for (int trial = 0; trial < 500; ++trial) {
        Model m{draw(8), draw(9), draw(13), draw(5), draw(15), draw(8),
                static_cast<std::size_t>(draw(10)), draw(30), draw(7), draw(8),
                1 + draw(4), draw(6)};
        std::array<Nanoseconds, 73> work{};
        const auto length = 1 + draw(73);
        for (auto& duration : work) duration = draw(10);
        const auto workload = std::span(work).first(length);
        for (auto plan : plans) {
            std::array<KernelEvent, 73> got{}, want{};
            const auto expected = tick(plan, m, workload, want);
            const auto actual = simulate(plan, m, workload, got);
            if (expected != actual || got != want)
                throw std::runtime_error("simulation differs from independent tick oracle");
        }
    }
}
