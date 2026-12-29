#include "check.hpp"

#include <limits>
#include <stdexcept>

using namespace evict_shield;

namespace test {

void reject(Config config) {
    try {
        SlotManager invalid(config);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}

}  // namespace test

int main() {
    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    constexpr auto max_id = (std::numeric_limits<ExpertId>::max)();
    test::reject({0, 1});
    test::reject({3, 4});
    test::reject({max_size, 0});

    SlotManager empty({0, 0});
    CHECK(empty.DecodeStep(42).status == Status::Blocked);
    CHECK(empty.EnterPrefill(0, 1));
    CHECK(empty.PrefillStep(max_id, 0).status == Status::Blocked);
    CHECK(!empty.Inspect(0) && !empty.Erase(0));
    CHECK(empty.Lookup(max_id) == no_slot && empty.CheckInvariants());

    SlotManager single({1, 0, max_size});
    CHECK(single.EnterPrefill(max_id, 0));
    CHECK(single.PrefillStep(1, 0).status == Status::InvalidToken);
    CHECK(single.ExitPrefill());
    CHECK(single.EnterPrefill(max_id, max_size));
    CHECK(single.PrefillStep(0, max_size).status == Status::InvalidToken);
    CHECK(single.PrefillStep(0, 0).promoted);
    CHECK(single.PrefillStep(max_id, max_size - 1).evicted == 0);
    CHECK(single.ExitPrefill());
    CHECK(single.DecodeStep(0).evicted == max_id);
    CHECK(single.CheckInvariants());

    SlotManager reserved({1, 1, 8});
    CHECK(reserved.EnterPrefill(0, 1));
    CHECK(reserved.PrefillStep(5, 0).status == Status::Blocked);
    CHECK(reserved.ExitPrefill());
    CHECK(reserved.DecodeStep(max_id).slot == 0);
    CHECK(reserved.EnterPrefill(1, 1));
    CHECK(reserved.PrefillStep(max_id, 0).status == Status::Hit);
    CHECK(reserved.PrefillStep(0, 0).status == Status::Blocked);
    CHECK(reserved.CheckInvariants());

    // Sustained churn at half table load exercises wraparound and gap closing.
    SlotManager churn({16, 0});
    for (ExpertId i = 0; i < 50000; ++i) {
        const auto key = i << 40;
        const auto result = churn.DecodeStep(key);
        CHECK(result.status == Status::Inserted);
        CHECK(churn.Lookup(key) == result.slot);
        if (i >= 16) {
            CHECK(result.evicted == ((i - 16) << 40));
            CHECK(churn.Lookup(*result.evicted) == no_slot);
        }
        CHECK(churn.CheckInvariants());
    }
}
