#include "workload.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

struct Input {
    wddm::VramBudget budget;
    wddm::Residency live;
    wddm::Residency target;
    std::uint64_t pending;
};

using Recording = std::array<Input, workload::epochs>;

struct Counts {
    std::uint64_t guarded{};
    std::uint64_t unguarded{};
    std::uint64_t unmet{};
};

bool record(const workload::Trace& trace, Recording& inputs, Counts& counts) {
    using namespace wddm;
    constexpr auto config = workload::config;
    WddmPressureGuard guard(config);
    ReplayBudgetSource before(trace.frames), after(trace.frames), baseline(trace.frames);
    auto live = workload::initial;
    auto target = live;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto incoming = trace.incoming_pages[i];
        const auto pending = incoming * config.kv_page_bytes;
        VramBudget sample{}, applied{}, unguarded{};
        before.set_workload_bytes(config.resident_bytes(live));
        if (!before.query(sample)) {
            return false;
        }
        inputs[i] = {sample, live, target, pending};
        const auto d = guard.step(sample, live, target, pending);
        live = d.actions.project(live);
        live.kv_pages += incoming;
        target.kv_pages += incoming;
        after.set_workload_bytes(config.resident_bytes(live));
        baseline.set_workload_bytes(config.resident_bytes(target));
        if (!after.query(applied) || !baseline.query(unguarded)) {
            return false;
        }
        counts.guarded += sample.shared_spill_bytes != 0 || applied.shared_spill_bytes != 0;
        counts.unguarded += unguarded.shared_spill_bytes != 0;
        counts.unmet += !d.can_proceed || applied.free_dedicated_vram() < config.min_headroom_bytes;
    }
    return true;
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr std::uint32_t repeats = 8;
    constexpr auto epochs = workload::traces * workload::epochs;
    Counts counts{};
    Clock::duration elapsed{};
    std::uint64_t checksum = 0;
    const wddm::WddmPressureGuard initial(workload::config);
    Recording inputs{};
    for (std::uint32_t seed = 1; seed <= workload::traces; ++seed) {
        if (!record(workload::generate(seed), inputs, counts)) {
            std::cerr << "Replay ended early\n";
            return 1;
        }
        const auto start = Clock::now();
        for (std::uint32_t rep = 0; rep < repeats; ++rep) {
            auto guard = initial;
            for (const auto& input : inputs) {
                const auto d = guard.step(input.budget, input.live, input.target, input.pending);
                checksum += d.actions.evict_dyn_expert_slots + d.actions.offload_kv_pages +
                            d.actions.restore_dyn_expert_slots + d.actions.reload_kv_pages +
                            static_cast<unsigned>(d.state);
            }
        }
        elapsed += Clock::now() - start;
    }
    const double ns = std::chrono::duration<double, std::nano>(elapsed).count() / (epochs * repeats);
    std::cout << workload::traces << " traces, " << epochs << " epochs, "
              << epochs * repeats << " timed decisions\n"
              << std::fixed << std::setprecision(2)
              << ns << " ns/step, " << 1000.0 / ns << " million steps/s\n"
              << "Guarded spill epochs " << counts.guarded
              << ", unguarded spill epochs " << counts.unguarded
              << ", unmet reservations " << counts.unmet
              << ", checksum " << checksum << '\n';
    return counts.guarded || counts.unmet || !counts.unguarded ? 1 : 0;
}
