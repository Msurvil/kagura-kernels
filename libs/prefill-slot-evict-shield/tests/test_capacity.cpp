#include "check.hpp"

using namespace evict_shield;

int main() {
    // Same-request hits leave FIFO order intact even with free Decode space.
    SlotManager fifo({5, 3});
    CHECK(fifo.EnterPrefill(1, 4));
    CHECK(fifo.PrefillStep(10, 0).status == Status::Inserted);
    CHECK(fifo.PrefillStep(11, 1).status == Status::Inserted);
    CHECK(fifo.PrefillStep(10, 2).status == Status::Hit);
    CHECK(fifo.PrefillStep(12, 3).evicted == 10);
    CHECK(fifo.scratch_count() == 2 && fifo.protected_count() == 0);
    CHECK(fifo.CheckInvariants());

    for (std::size_t n = 0; n <= 24; ++n) {
        for (std::size_t floor = 0; floor <= n; ++floor) {
            SlotManager manager({n, floor});
            for (ExpertId id = 0; id < n; ++id) {
                CHECK(manager.DecodeStep(id).status == Status::Inserted);
            }
            CHECK(manager.EnterPrefill(1, 256));
            for (std::size_t i = 0; i < 256; ++i) {
                const auto access = manager.PrefillStep(1000 + i, i);
                CHECK(access.status == (floor == n ? Status::Blocked : Status::Inserted));
                CHECK(manager.protected_count() + manager.scratch_count() == n);
                CHECK(manager.protected_count() >= floor);
                CHECK(manager.scratch_count() <= n - floor);
                if (i >= n - floor && floor != n) {
                    CHECK(access.evicted == 1000 + i - (n - floor));
                }
                CHECK(manager.CheckInvariants());
            }
            CHECK(manager.protected_count() == floor);
            for (ExpertId id = n - floor; id < n; ++id) {
                CHECK(manager.Lookup(id) != no_slot);
            }
            CHECK(manager.ExitPrefill());
            for (ExpertId i = 0; i < n; ++i) {
                CHECK(manager.DecodeStep(i + 5000).status == Status::Inserted);
            }
            CHECK(manager.protected_count() == n && manager.scratch_count() == 0);
            for (ExpertId i = 0; i < n; ++i) {
                CHECK(manager.Erase(i + 5000));
                CHECK(!manager.Erase(i + 5000));
                CHECK(manager.CheckInvariants());
            }
            CHECK(manager.protected_count() == 0);
            CHECK(manager.EnterPrefill(2, 1));
            for (ExpertId i = 0; i < n; ++i) {
                const auto result = manager.PrefillStep(i, 0);
                CHECK(result.status == (floor == n ? Status::Blocked : Status::Inserted));
            }
            CHECK(manager.scratch_count() == n - floor);
            CHECK(manager.ExitPrefill());
            for (ExpertId i = 0; i < floor; ++i) {
                CHECK(!manager.DecodeStep(100 + i).evicted);
            }
            CHECK(manager.protected_count() == floor);
            CHECK(manager.CheckInvariants());
        }
    }
}
