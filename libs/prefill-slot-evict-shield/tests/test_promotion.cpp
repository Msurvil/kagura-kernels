#include "check.hpp"

using namespace evict_shield;

int main() {
    SlotManager manager({8, 3, 2});
    CHECK(manager.EnterPrefill(42, 10));
    const auto a = manager.PrefillStep(1, 0);
    CHECK(!a.promoted);
    for (std::size_t i = 1; i <= 7; ++i) {
        const auto repeated = manager.PrefillStep(1, i);
        CHECK(repeated.status == Status::Hit && !repeated.promoted);
    }
    CHECK(manager.PrefillStep(2, 7).status == Status::Inserted);
    const auto at_tail = manager.PrefillStep(2, 8);
    CHECK(at_tail.promoted && at_tail.status == Status::Hit);
    const auto last = manager.PrefillStep(3, 9);
    CHECK(last.status == Status::Inserted && last.promoted);
    CHECK(manager.Inspect(last.slot)->queue == Queue::DecodeProtected);
    CHECK(manager.ExitPrefill());
    CHECK(!manager.DecodeStep(1).promoted);
    CHECK(manager.Inspect(a.slot)->queue == Queue::PrefillScratch);
    CHECK(manager.EnterPrefill(42, 100));  // More input for the same request.
    CHECK(!manager.PrefillStep(1, 0).promoted);
    CHECK(!manager.PrefillStep(4, 0).promoted);
    CHECK(manager.ExitPrefill());
    CHECK(manager.EnterPrefill(0, 10));
    const auto across = manager.PrefillStep(1, 0);
    CHECK(across.promoted && across.slot == a.slot && !across.evicted);
    CHECK(!manager.PrefillStep(1, 1).promoted);
    CHECK(manager.ExitPrefill());
    CHECK(manager.DecodeStep(4).promoted);
    CHECK(manager.scratch_count() == 0 && manager.protected_count() == 4);
    CHECK(manager.CheckInvariants());

    // A promotion must survive subsequent one-shot misses under pressure.
    SlotManager scan({4, 2});
    CHECK(scan.DecodeStep(1).slot != no_slot);
    CHECK(scan.DecodeStep(2).slot != no_slot);
    CHECK(scan.EnterPrefill(1, 2));
    CHECK(scan.PrefillStep(3, 0).status == Status::Inserted);
    CHECK(scan.PrefillStep(4, 1).status == Status::Inserted);
    CHECK(scan.ExitPrefill() && scan.EnterPrefill(2, 32));
    CHECK(scan.PrefillStep(3, 0).promoted);
    for (std::size_t token = 1; token < 32; ++token) {
        CHECK(scan.PrefillStep(4 + token, token).evicted == 3 + token);
        CHECK(scan.Lookup(3) != no_slot && scan.protected_count() == 3);
    }
    CHECK(scan.ExitPrefill() && scan.EnterPrefill(3, 1));
    CHECK(scan.PrefillStep(99, 0).evicted == 3);
    CHECK(scan.CheckInvariants());

    // An all-tail prompt can use all the slots above the floor.
    SlotManager short_prompt({4, 2, 8});
    for (ExpertId i = 0; i < 4; ++i) {
        CHECK(short_prompt.DecodeStep(i).status == Status::Inserted);
    }
    CHECK(short_prompt.EnterPrefill(1, 2));
    CHECK(short_prompt.PrefillStep(4, 0).evicted == 0);
    CHECK(short_prompt.PrefillStep(5, 1).evicted == 1);
    CHECK(short_prompt.Lookup(4) != no_slot && short_prompt.CheckInvariants());

    // Sustained tail admissions cannot churn the Decode floor.
    SlotManager full({10, 7, 32});
    for (ExpertId i = 0; i < 10; ++i) {
        CHECK(full.DecodeStep(i).status == Status::Inserted);
    }
    CHECK(full.EnterPrefill(9, 64));
    for (std::size_t i = 0; i < 64; ++i) {
        CHECK(full.PrefillStep(100 + i, i).promoted == (i >= 32));
        for (ExpertId id = 3; id < 10; ++id) {
            CHECK(full.Lookup(id) != no_slot);
        }
        CHECK(full.CheckInvariants());
    }
    CHECK(full.scratch_count() == 0);
    for (ExpertId id = 161; id <= 163; ++id) {
        CHECK(full.Lookup(id) != no_slot);
    }
}
