#include "check.hpp"
#include "moe/scheduler.hpp"

#include <atomic>

namespace {

struct Audit {
    moe::Batch batch;
    std::atomic<unsigned> first[16][17]{};
    std::atomic<unsigned> second[16][13]{};
};

template<bool First>
void record(void* context, moe::Tile tile) noexcept {
    auto& audit = *static_cast<Audit*>(context);
    const auto b = audit.batch;
    test::check(tile.expert < b.experts && tile.worker < 6 && tile.tokens == b.tokens);
    test::check(tile.index < (First ? b.p1_tiles : b.p2_tiles));
    auto& count = First ? audit.first[tile.expert][tile.index]
                        : audit.second[tile.expert][tile.index];
    test::check(count.fetch_add(1) == 0);
}

} // namespace

int main() {
    moe::Pool pool(6);
    for (unsigned k = 1; k <= 16; ++k) {
        for (unsigned m = 1; m <= 8; ++m) {
            for (auto schedule : {moe::Schedule::two_barrier, moe::Schedule::per_expert}) {
                Audit audit{{k, m, (k * m) % 17 + 1, (k + m) % 13 + 1}};
                pool.run({audit.batch, &audit, record<true>, record<false>}, schedule);
                for (unsigned e = 0; e < k; ++e) {
                    for (unsigned i = 0; i < audit.batch.p1_tiles; ++i) {
                        test::check(audit.first[e][i] == 1);
                    }
                    for (unsigned i = 0; i < audit.batch.p2_tiles; ++i) {
                        test::check(audit.second[e][i] == 1);
                    }
                }
            }
        }
    }
}
