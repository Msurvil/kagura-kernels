#include "check.hpp"

using namespace evict_shield;

int main() {
    SlotManager layer({4, 2, 1});
    SlotManager other({4, 2, 1});
    CHECK(layer.phase() == Phase::Decode);
    CHECK(!layer.ExitPrefill());
    CHECK(layer.PrefillStep(3, 0).status == Status::WrongPhase);
    const auto first = layer.DecodeStep(3);
    CHECK(first.status == Status::Inserted && !first.evicted);
    CHECK(layer.DecodeStep(3).slot == first.slot);
    CHECK(layer.EnterPrefill(5, 2));
    CHECK(!layer.EnterPrefill(6, 100));
    CHECK(layer.phase() == Phase::Prefill);
    CHECK(layer.DecodeStep(1).status == Status::WrongPhase);
    CHECK(layer.PrefillStep(1, 2).status == Status::InvalidToken);
    CHECK(layer.Lookup(1) == no_slot);
    CHECK(layer.PrefillStep(3, 0).slot == first.slot);
    CHECK(layer.PrefillStep(1, 0).status == Status::Inserted);
    CHECK(!layer.PrefillStep(1, 0).promoted);
    CHECK(layer.PrefillStep(4, 1).promoted);
    CHECK(layer.ExitPrefill());
    CHECK(layer.DecodeStep(1).status == Status::Hit);
    CHECK(layer.scratch_count() == 1);
    CHECK(layer.protected_count() == 2);
    CHECK(other.protected_count() == 0 && other.Lookup(3) == no_slot);
    CHECK(layer.CheckInvariants() && other.CheckInvariants());

    // A second Decode reference earns frequency protection over newer insertions.
    SlotManager slru({4, 2});
    for (ExpertId id = 0; id < 4; ++id) {
        CHECK(slru.DecodeStep(id).status == Status::Inserted);
    }
    CHECK(slru.DecodeStep(0).status == Status::Hit);
    CHECK(slru.DecodeStep(4).evicted == 1);
    CHECK(slru.DecodeStep(2).status == Status::Hit);
    CHECK(slru.DecodeStep(3).status == Status::Hit);
    CHECK(slru.DecodeStep(0).status == Status::Hit);
    CHECK(slru.DecodeStep(4).status == Status::Hit);
    CHECK(slru.DecodeStep(5).evicted == 2);  // Oldest frequent entry was demoted.
    CHECK(slru.EnterPrefill(7, 3));
    CHECK(slru.PrefillStep(3, 0).status == Status::Hit);
    CHECK(slru.PrefillStep(6, 1).evicted == 5);
    CHECK(slru.PrefillStep(7, 2).evicted == 3);  // Prefill hits don't train Decode LRU.
    CHECK(slru.CheckInvariants());
}
