#include "support.hpp"

#include <array>

namespace test {

void verify_plan(const prefill_io::WaveScheduler& plan) {
    using namespace prefill_io;
    const auto experts = plan.experts();
    const auto cold = plan.cold_order();
    const auto limits = plan.limits();
    std::array<bool, 128> seen{};
    auto tier = Residency::VramResident;
    std::size_t previous = 0;
    std::size_t cold_index = 0;
    for (const auto id : plan.compute_order()) {
        CHECK(id < experts.size() && !seen[id]);
        const auto& e = experts[id];
        const auto current = prefill_io::classify(e);
        CHECK(e.tok_cnt && current >= tier);
        if (current == Residency::StorageCold) {
            CHECK(cold_index < cold.size() && cold[cold_index++] == id);
            if (current == tier) {
                const auto& prev = experts[previous];
                const auto lhs = prev.tok_cnt * e.bytes;
                const auto rhs = e.tok_cnt * prev.bytes;
                CHECK(lhs > rhs || (lhs == rhs && previous < id));
            }
        } else if (current == tier && seen[previous]) {
            CHECK(previous < id);
        }
        seen[id] = true;
        tier = current;
        previous = id;
    }
    CHECK(cold_index == cold.size());
    for (std::size_t id = 0; id < experts.size(); ++id) {
        CHECK(seen[id] == (experts[id].tok_cnt > 0));
    }

    std::size_t next = 0;
    std::size_t last_prefix = 0;
    for (const auto& wave : plan.waves()) {
        CHECK(wave.count > 0 && wave.count <= limits.max_qd);
        CHECK(wave.first == next && next + wave.count <= cold.size());
        CHECK(last_prefix <= wave.after_copies && wave.after_copies <= next);
        std::uint64_t live = 0;
        for (std::size_t i = wave.after_copies; i < next; ++i) {
            live += experts[cold[i]].bytes;
        }
        if (wave.after_copies > 0) {
            const auto prior = experts[cold[wave.after_copies - 1]].bytes;
            CHECK(live + prior + experts[cold[next]].bytes > limits.max_staging_bytes);
        }
        std::uint64_t sum = 0;
        for (const auto id : cold.subspan(next, wave.count)) {
            sum += experts[id].bytes;
        }
        CHECK(wave.bytes == sum && live + sum <= limits.max_staging_bytes);
        last_prefix = wave.after_copies;
        next += wave.count;
    }
    CHECK(next == cold.size());
}

void verify_peaks(const prefill_io::WaveScheduler& plan, const prefill_io::TimelineEvaluator& sim) {
    const auto times = sim.timeline();
    std::size_t peak_qd = 0;
    std::uint64_t peak_bytes = 0;
    for (const auto id : plan.cold_order()) {
        const auto now = times[id].read_start_ns;
        std::size_t qd = 0;
        std::uint64_t bytes = 0;
        for (const auto other : plan.cold_order()) {
            const auto& event = times[other];
            if (event.read_start_ns <= now) {
                qd += now < event.read_end_ns ? 1u : 0u;
                if (now < event.h2d_end_ns) {
                    bytes += plan.experts()[other].bytes;
                }
            }
        }
        peak_qd = std::max(peak_qd, qd);
        peak_bytes = std::max(peak_bytes, bytes);
    }
    CHECK(peak_qd == sim.metrics().peak_qd && peak_qd <= plan.limits().max_qd);
    CHECK(peak_bytes == sim.metrics().peak_staging_bytes);
    CHECK(peak_bytes <= plan.limits().max_staging_bytes);
}

} // namespace test

int main() {
    using namespace prefill_io;
    std::array<Expert, 128> layer{};
    WaveScheduler plan(layer.size());
    TimelineEvaluator sim(layer.size());
    test::Generator rng{0x4b280fa1};
    for (int iteration = 0; iteration < 400; ++iteration) {
        const auto slice = std::span(layer).first(rng.next(129));
        for (auto& e : slice) {
            e = {rng.next(8), 1u + rng.next(1024), rng.next(4) == 0, rng.next(4) == 0};
        }
        CHECK(plan.plan(slice, {1024u + rng.next(16384), 1u + rng.next(32)}) == Status::Ok);
        test::verify_plan(plan);
        for (const auto policy : {Policy::Waves, Policy::IdPrefetch, Policy::Sequential}) {
            CHECK(sim.evaluate(plan, {5, 912, 2500, 17, 3}, policy) == Status::Ok);
            test::verify_peaks(plan, sim);
        }
    }
}
