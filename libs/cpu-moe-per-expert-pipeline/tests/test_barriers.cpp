#include "check.hpp"
#include "moe/scheduler.hpp"

#include <atomic>
#include <thread>

namespace {

constexpr moe::Batch batch{7, 3, 11, 5};
constexpr unsigned total = batch.experts * batch.p1_tiles;

struct Counts {
    std::atomic<unsigned> producers{};
    std::atomic<unsigned> consumers{};
};

void produce(void* context, moe::Tile tile) noexcept {
    auto& state = *static_cast<Counts*>(context);
    if (!tile.expert && !tile.index) {
        while (state.producers.load() != total - 1) {
            std::this_thread::yield();
        }
        test::check(state.consumers.load() == 0);
    }
    ++state.producers;
}

void consume(void* context, moe::Tile) noexcept {
    auto& state = *static_cast<Counts*>(context);
    test::check(state.producers.load() == total);
    ++state.consumers;
}

} // namespace

int main() {
    moe::Pool pool(4);
    for (int i = 0; i < 100; ++i) {
        Counts state;
        moe::RoundStats stats{};
        pool.run({batch, &state, produce, consume}, moe::Schedule::two_barrier, &stats);
        test::check(state.consumers == batch.experts * batch.p2_tiles);
    }
}
