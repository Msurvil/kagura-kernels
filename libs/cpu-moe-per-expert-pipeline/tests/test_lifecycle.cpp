#include "check.hpp"
#include "moe/scheduler.hpp"

#include <atomic>
#include <thread>

namespace {

void noop(void*, moe::Tile) noexcept {}

void hold(void* context, moe::Tile) noexcept {
    auto& state = *static_cast<std::atomic<unsigned>*>(context);
    state.store(1);
    state.notify_one();
    state.wait(1);
}

} // namespace

int main() {
    const moe::Work idle{{1, 1, 1, 1}, nullptr, noop, noop};
    for (int i = 0; i < 32; ++i) {
        moe::Pool pool(1);
        test::check(pool.workers() == 1);
        moe::RoundStats stats{123};
        pool.run(idle, moe::Schedule::per_expert, &stats);
        test::check(stats.dependency_wait_ns == 0);
        stats.dependency_wait_ns = 456;
        pool.run(idle, moe::Schedule::two_barrier, &stats);
        test::check(stats.dependency_wait_ns == 0);
    }
    moe::Pool pool(2);
    std::atomic<unsigned> state{};
    std::thread owner([&] { pool.run({idle.batch, &state, hold, noop}); });
    state.wait(0);
    test::rejects<std::logic_error>([&] { pool.run(idle); });
    state.store(2);
    state.notify_one();
    owner.join();
    pool.run(idle);
}
