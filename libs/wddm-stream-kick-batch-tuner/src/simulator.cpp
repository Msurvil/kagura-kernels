#include "wddm/simulator.hpp"

#include <algorithm>
#include <limits>

namespace wddm {
namespace {

constexpr auto limit = std::numeric_limits<Nanoseconds>::max();

Nanoseconds add(Nanoseconds a, Nanoseconds b) {
    if (b > limit - a) throw std::overflow_error("queue time overflow");
    return a + b;
}

Nanoseconds multiply(Nanoseconds a, Nanoseconds b) {
    if (a && b > limit / a) throw std::overflow_error("queue time overflow");
    return a * b;
}

// The first poll samples at the end of its call. Jump directly to the
// successful poll, even for workloads that would spin for billions of calls.
void complete(Measurement& time, const Model& m, Nanoseconds finish) {
    const auto record = add(time.submit_ns, m.record_ns);
    const auto visible = add(std::max(record, finish), m.visibility_ns);
    time.polls = 1;
    time.wall_ns = add(record, m.poll_ns);
    if (time.wall_ns < visible) {
        const auto stride = add(m.poll_ns, m.poll_pause_ns);
        const auto delta = visible - time.wall_ns;
        const auto more = (delta - 1) / stride + 1;
        time.polls = add(time.polls, more);
        time.wall_ns = add(time.wall_ns, multiply(more, stride));
    }
    time.polling_ns = time.wall_ns - record;
}

} // namespace

Simulation simulate(Plan plan, const Model& m, std::span<const Nanoseconds> work,
                    std::span<KernelEvent> trace) {
    if (!plan.valid() || !m.poll_ns || (!trace.empty() && trace.size() < work.size()))
        throw std::invalid_argument("invalid plan, polling cost or trace size");

    Simulation result;
    if (work.empty()) return result;

    auto& host = result.time.submit_ns;
    auto& gpu = result.last_finish_ns;
    Nanoseconds driver = 0;
    std::size_t first = 0;  // Index of first command not yet dispatched.
    const auto dispatch = [&](std::size_t end, Nanoseconds release) {
        if (first == end) return;
        ++result.dispatches;
        driver = add(std::max(driver, release), m.dispatch_ns);
        const auto ready = add(driver, m.transit_ns);
        for (; first < end; ++first) {
            const auto start = std::max(gpu, ready);
            auto& times = result.time.gpu;
            if (first == 0) {
                result.first_start_ns = start;
            } else {
                const auto gap = start - gpu;
                times.idle_ns = add(times.idle_ns, gap);
                times.max_gap_ns = std::max(times.max_gap_ns, gap);
            }
            gpu = add(start, work[first]);
            times.busy_ns = add(times.busy_ns, work[first]);
            if (!trace.empty()) trace[first] = {release, ready, start, gpu};
        }
    };

    std::size_t submitted = 0;
    Nanoseconds opened = 0;
    const auto advance = [&](Nanoseconds cost) {
        host = add(host, cost);
        // A timeout at exactly the next enqueue time releases older work first.
        if (m.timeout_ns && first < submitted && host - opened >= m.timeout_ns)
            dispatch(submitted, opened + m.timeout_ns);
    };

    while (submitted < work.size()) {
        const auto count = plan.batch_size(work.size() - submitted);
        ++result.batches;
        if (plan.mode == Mode::graph) {
            host = add(host, add(m.graph_launch_ns, multiply(count, m.graph_node_ns)));
            submitted += count;
        } else {
            for (std::size_t n = 0; n < count; ++n) {
                advance(m.launch_ns);
                if (first == submitted) opened = host;
                ++submitted;
                if (m.buffer_capacity && submitted - first == m.buffer_capacity)
                    dispatch(submitted, host);
            }
            advance(m.query_ns);
        }
        dispatch(submitted, host);
    }
    complete(result.time, m, gpu);
    return result;
}

} // namespace wddm
