#include "support.hpp"

#include <array>

namespace test {

struct Reference {
    prefill_io::Metrics metrics{};
    std::array<prefill_io::ExpertTimes, 10> times{};
};

std::uint64_t duration(std::uint64_t bytes, std::uint32_t rate, std::uint32_t latency) {
    return latency + (bytes * 1000 + rate - 1) / rate;
}

// A clocked model for short traces. At each tick scan the pending operations
// and start any eligible work. It knows nothing about wave boundaries.
Reference tick_model(const prefill_io::WaveScheduler& plan, prefill_io::Timing timing,
                     prefill_io::Policy policy) {
    using namespace prefill_io;
    std::vector<std::size_t> work, copies, reads;
    const auto layer = plan.experts();
    if (policy == Policy::Waves) {
        work.assign(plan.compute_order().begin(), plan.compute_order().end());
    } else {
        for (std::size_t i = 0; i < layer.size(); ++i) {
            if (layer[i].tok_cnt) {
                work.push_back(i);
            }
        }
    }
    for (const auto id : work) {
        if (!layer[id].in_vram) {
            copies.push_back(id);
            if (!layer[id].in_ram) {
                reads.push_back(id);
            }
        }
    }

    Reference ref;
    auto& metrics = ref.metrics;
    std::size_t gpu = 0, copy = 0, read = 0;
    std::uint64_t copy_free = 0;
    for (std::uint64_t now = 0; gpu < work.size(); ++now) {
        CHECK(now < 10000);
        const auto allowed = [&](std::size_t id) {
            return policy != Policy::Sequential ||
                (now >= metrics.makespan_ns && id == work[gpu]);
        };
        std::size_t depth = 0;
        std::uint64_t staged = 0;
        for (std::size_t i = 0; i < read; ++i) {
            const auto id = reads[i];
            const auto& t = ref.times[id];
            if (t.read_end_ns > now) {
                ++depth;
            }
            if (!t.h2d_end_ns || now < t.h2d_end_ns) {
                staged += layer[id].bytes;
            }
        }
        while (read < reads.size() && depth < plan.limits().max_qd) {
            const auto id = reads[read];
            const auto bytes = layer[id].bytes;
            if (!allowed(id) || staged + bytes > plan.limits().max_staging_bytes) {
                break;
            }
            auto& t = ref.times[id];
            t.read_start_ns = now;
            t.read_end_ns = now + test::duration(bytes, timing.read_bytes_per_us,
                                                timing.read_latency_ns);
            staged += bytes;
            ++depth;
            ++read;
        }
        metrics.peak_qd = std::max(metrics.peak_qd, depth);
        metrics.peak_staging_bytes = std::max(metrics.peak_staging_bytes, staged);
        if (copy < copies.size() && now >= copy_free) {
            const auto id = copies[copy];
            auto& t = ref.times[id];
            if (allowed(id) && (layer[id].in_ram || (t.read_end_ns && t.read_end_ns <= now))) {
                t.h2d_start_ns = now;
                t.h2d_end_ns = now + test::duration(layer[id].bytes, timing.h2d_bytes_per_us,
                                                   timing.h2d_latency_ns);
                copy_free = t.h2d_end_ns;
                ++copy;
            }
        }
        const auto id = work[gpu];
        auto& t = ref.times[id];
        if (metrics.makespan_ns <= now &&
            (layer[id].in_vram || (t.h2d_end_ns && t.h2d_end_ns <= now))) {
            const auto busy = layer[id].tok_cnt * timing.compute_ns_per_token;
            t.compute_start_ns = now;
            t.compute_end_ns = now + busy;
            metrics.gpu_busy_ns += busy;
            metrics.makespan_ns = t.compute_end_ns;
            ++gpu;
        }
    }
    return ref;
}

} // namespace test

int main() {
    using namespace prefill_io;
    test::Generator rng{0x984291f};
    std::array<Expert, 10> layer{};
    WaveScheduler plan(layer.size());
    TimelineEvaluator sim(layer.size());
    for (int trial = 0; trial < 512; ++trial) {
        const Timing timing{1 + rng.next(8), 101 + rng.next(2500), 101 + rng.next(2500),
                            rng.next(9), rng.next(5)};
        for (auto& e : layer) {
            e = {rng.next(7), 1 + rng.next(16), rng.next(5) == 0, rng.next(4) == 0};
        }
        const Limits limits{16 + rng.next(40), 1 + rng.next(5)};
        CHECK(plan.plan(layer, limits) == Status::Ok);
        for (const auto policy : {Policy::Sequential, Policy::IdPrefetch, Policy::Waves}) {
            const auto ref = test::tick_model(plan, timing, policy);
            for (int repeat = 0; repeat < 2; ++repeat) {
                CHECK(sim.evaluate(plan, timing, policy) == Status::Ok);
                CHECK(sim.metrics() == ref.metrics);
                CHECK(std::ranges::equal(sim.timeline(), ref.times));
            }
        }
    }
}
