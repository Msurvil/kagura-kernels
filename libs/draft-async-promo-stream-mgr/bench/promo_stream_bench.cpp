#include "draft_promo/manager.hpp"
#include "draft_promo/sim_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace dp = draft_promo;

namespace {

void require(bool condition) {
    if (!condition) {
        std::fputs("unexpected benchmark state\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

dp::Work idle(std::uint64_t ticks) {
    return {[](void*, dp::Access) noexcept {}, nullptr, ticks};
}

double time_fsm(unsigned cycles) {
    dp::SimBackend backend(1);
    dp::PromotionManager manager(backend, {1, 1, 1, 0});
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i = 1; i <= cycles; ++i) {
        require(manager.begin_round(i));
        require(manager.try_promote(0, i, idle(1)).status == dp::Status::Submitted);
        require(backend.advance_to(backend.now() + 1));
        require(manager.try_read(0, i, idle(1)).status == dp::Status::Submitted);
        require(manager.evict(0, i) == dp::Status::EvictPending);
        require(backend.advance_to(backend.now() + 1));
        manager.poll();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    require(backend.completed(dp::Stream::Compute) == cycles);
    return std::chrono::duration<double, std::nano>(elapsed).count() / (5.0 * cycles);
}

void overhead() {
    time_fsm(10000);
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        sample = time_fsm(200000);
    }
    std::sort(samples.begin(), samples.end());
    const auto ns = samples[samples.size() / 2];
    std::printf("FSM median: %.2f ns/op, %.2f million ops/s (5 calls/cycle)\n", ns, 1000.0 / ns);
}

unsigned convergence(unsigned budget, unsigned cooldown) {
    constexpr unsigned slots = 12;
    dp::SimBackend backend(slots);
    dp::PromotionManager manager(backend, {1, slots, budget, cooldown});
    unsigned epoch = 0;
    const auto fill = [&](unsigned first) {
        for (unsigned step = 1; step <= 100; ++step) {
            require(manager.begin_round(++epoch));
            for (unsigned i = 0; i < slots; ++i) {
                const auto result = manager.try_promote(0, first + i, idle(5));
                if (result.status == dp::Status::BudgetExhausted ||
                    result.status == dp::Status::CoolingDown) {
                    break;
                }
                require(result.status == dp::Status::Submitted ||
                        result.status == dp::Status::AlreadyPresent);
            }
            require(manager.promotions_used(0).value() <= budget);
            require(backend.advance_to(backend.now() + 20));
            std::array<bool, slots> ready{};
            for (unsigned i = 0; i < slots; ++i) {
                const auto info = manager.inspect(0, i).value();
                if (info.state == dp::SlotState::Ready && info.expert >= first &&
                    info.expert < first + slots) {
                    ready[info.expert - first] = true;
                }
            }
            if (std::all_of(ready.begin(), ready.end(), [](bool present) { return present; })) {
                return step;
            }
        }
        return 0u;
    };
    require(fill(0) != 0);
    const auto steps = fill(1000);
    require(steps != 0);
    return steps;
}

void overlap(const char* name, std::array<unsigned, 4> costs) {
    constexpr unsigned rounds = 4096;
    constexpr unsigned compute_ticks = 10;
    dp::SimBackend backend(2);
    dp::PromotionManager manager(backend, {1, 2, 1, 1});
    require(backend.wait(manager.try_promote(0, 0, idle(1)).fence));
    const auto start = backend.now();
    unsigned hits = 0;
    std::uint64_t transfer_ticks = 0;
    std::uint64_t stalls = 0;
    for (unsigned i = 0; i < rounds; ++i) {
        require(manager.begin_round(i + 1));
        const auto cost = costs[i % costs.size()];
        transfer_ticks += cost;
        const auto read = manager.try_read(0, i, idle(compute_ticks));
        const auto copy = manager.try_promote(0, i + 1, idle(cost));
        require(backend.wait(read.fence));
        const auto deadline = backend.now();
        if (backend.signaled(copy.fence)) {
            ++hits;
        } else {
            require(backend.wait(copy.fence));
        }
        stalls += backend.now() - deadline;
    }
    const auto elapsed = backend.now() - start;
    require(elapsed == rounds * compute_ticks + stalls && stalls <= transfer_ticks);
    const auto hidden = static_cast<double>(transfer_ticks - stalls) / static_cast<double>(transfer_ticks);
    std::printf("%s: %.2f%% zero-stall rounds, %.2f%% transfer time hidden, %.2f ticks/round\n",
                name, 100.0 * hits / rounds, 100.0 * hidden, static_cast<double>(elapsed) / rounds);
}

} // namespace

int main() {
    ::overhead();
    for (unsigned budget = 1; budget <= 4; ++budget) {
        const auto steps = ::convergence(budget, 2);
        std::printf("12-expert shift, budget %u, cooldown 2: %u rounds\n", budget, steps);
    }
    std::printf("12-expert shift, budget 4, cooldown 5: %u rounds\n", ::convergence(4, 5));
    ::overlap("8-tick copies", {8, 8, 8, 8});
    ::overlap("mixed copies", {6, 8, 10, 16});
}
