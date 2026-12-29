#include "check.hpp"
#include "moe/scheduler.hpp"

#include <atomic>
#include <bit>

namespace {

struct Handoff {
    std::atomic<bool> slow_started{};
    std::atomic<bool> slow_done{};
    std::atomic<unsigned> consumers{};
    std::atomic<unsigned> arrivals{};
    unsigned publisher = 0;
};

void first(void* context, moe::Tile tile) noexcept {
    auto& state = *static_cast<Handoff*>(context);
    if (tile.expert == 0) {
        state.slow_started.store(true);
        state.slow_started.notify_all();
        // A global phase barrier would deadlock this round.
        for (unsigned seen = state.arrivals.load(); seen < 2; seen = state.arrivals.load()) {
            state.arrivals.wait(seen);
        }
        state.slow_done.store(true);
    } else {
        state.slow_started.wait(false);
        state.publisher = tile.worker;
    }
}

void second(void* context, moe::Tile tile) noexcept {
    auto& state = *static_cast<Handoff*>(context);
    if (tile.expert == 0) {
        test::check(state.slow_done.load());
        return;
    }
    test::check(!state.slow_done.load());
    state.consumers.fetch_or(1u << tile.worker);
    if (state.arrivals.fetch_add(1) == 0) {
        state.arrivals.wait(1);
    } else {
        state.arrivals.notify_all();
    }
}

} // namespace

int main() {
    moe::Pool pool(3);
    for (int i = 0; i < 50; ++i) {
        Handoff state;
        pool.run({{2, 1, 1, 2}, &state, first, second});
        const unsigned mask = state.consumers.load();
        test::check(std::popcount(mask) == 2);
        test::check((mask & ~(1u << state.publisher)) != 0);
    }
}
