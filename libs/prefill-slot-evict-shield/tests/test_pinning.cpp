#include "check.hpp"

using namespace evict_shield;

int main() {
    SlotManager manager({4, 2, 1});
    CHECK(!manager.Pin(0) && !manager.Pin(no_slot));
    CHECK(!manager.Unpin(4) && !manager.Unpin(no_slot));
    for (ExpertId i = 0; i < 4; ++i) {
        const auto inserted = manager.DecodeStep(i);
        CHECK(manager.Pin(inserted.slot));
    }
    const auto locked = manager.Lookup(0);
    CHECK(manager.Pin(locked));
    CHECK(manager.Inspect(locked)->pins == 2 && manager.pinned_count() == 4);
    CHECK(!manager.Erase(0));
    CHECK(manager.DecodeStep(0).slot == locked);
    CHECK(manager.DecodeStep(4).status == Status::Blocked);
    CHECK(manager.Unpin(locked));
    CHECK(manager.EnterPrefill(1, 6));
    const auto blocked = manager.PrefillStep(10, 0);
    CHECK(blocked.status == Status::Blocked && !blocked.evicted && blocked.slot == no_slot);
    CHECK(manager.Unpin(manager.Lookup(2)));
    CHECK(manager.Unpin(manager.Lookup(1)));
    const auto scratch = manager.PrefillStep(10, 1);
    CHECK(scratch.evicted == 2);
    CHECK(manager.Pin(scratch.slot));
    const auto second = manager.PrefillStep(11, 2);
    CHECK(second.evicted == 1);
    CHECK(manager.Pin(second.slot));
    CHECK(manager.Unpin(locked));
    CHECK(!manager.Unpin(locked));
    CHECK(manager.PrefillStep(12, 3).status == Status::Blocked);
    CHECK(manager.PrefillStep(10, 5).promoted);
    CHECK(manager.Inspect(scratch.slot)->pins == 1);
    CHECK(!manager.Erase(10));
    CHECK(manager.PrefillStep(13, 5).status == Status::Blocked);
    CHECK(manager.CheckInvariants());
    CHECK(manager.ExitPrefill());
    CHECK(manager.DecodeStep(13).evicted == 0);
    CHECK(manager.Unpin(second.slot));
    CHECK(manager.DecodeStep(14).evicted == 11);
    CHECK(manager.Unpin(scratch.slot));
    CHECK(manager.DecodeStep(15).evicted == 10);
    CHECK(manager.Unpin(manager.Lookup(3)));
    CHECK(manager.pinned_count() == 0);
    CHECK(manager.CheckInvariants());

    // A fully pinned frequent segment cannot supply a demotion candidate.
    SlotManager pair({2, 1});
    const auto one = pair.DecodeStep(1);
    CHECK(pair.DecodeStep(1).status == Status::Hit);
    CHECK(pair.Pin(one.slot));
    CHECK(pair.DecodeStep(2).status == Status::Inserted);
    CHECK(pair.DecodeStep(2).status == Status::Hit);
    CHECK(pair.DecodeStep(3).evicted == 2);
    CHECK(pair.Lookup(1) == one.slot && pair.CheckInvariants());
}
