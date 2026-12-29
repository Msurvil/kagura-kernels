#include "check.hpp"
#include "moe/scheduler.hpp"

#include <thread>

namespace {

// Ordinary data exercises publication through the pool, including reuse
// immediately after the caller observes round completion.
struct State {
    unsigned round;
    unsigned rows;
    unsigned hidden[16][31];
    unsigned results[16][19];
};

unsigned marker(unsigned round, unsigned expert, unsigned row) noexcept {
    return (round * 16 + expert) * 32 + row;
}

void fill_rows(void* context, moe::Tile tile) noexcept {
    auto& state = *static_cast<State*>(context);
    const auto value = ::marker(state.round, tile.expert, tile.index);
    if (value % 29 == 0) {
        std::this_thread::yield();
    }
    state.hidden[tile.expert][tile.index] = value;
}

void read_rows(void* context, moe::Tile tile) noexcept {
    auto& state = *static_cast<State*>(context);
    for (unsigned row = 0; row < state.rows; ++row) {
        test::check(state.hidden[tile.expert][row] == ::marker(state.round, tile.expert, row));
    }
    state.results[tile.expert][tile.index] = state.round;
}

} // namespace

int main() {
    moe::Pool pool(12);
    State state{};
    for (unsigned i = 1; i <= 2000; ++i) {
        const moe::Batch batch{i % 16 + 1, i % 8 + 1, i % 31 + 1, i % 19 + 1};
        state.round = i;
        state.rows = batch.p1_tiles;
        moe::RoundStats stats{};
        const auto mode = i % 5 ? moe::Schedule::per_expert : moe::Schedule::two_barrier;
        pool.run({batch, &state, fill_rows, read_rows}, mode, i % 3 ? nullptr : &stats);
        for (unsigned e = 0; e < batch.experts; ++e) {
            for (unsigned row = 0; row < batch.p2_tiles; ++row) {
                test::check(state.results[e][row] == i);
            }
        }
    }
}
