#include "support.hpp"

#include <array>

int main() {
    using namespace test;
    ring r(13, 65, format::fp32, 12);
    history reference;
    test::append_committed(r, reference, 10);

    // Two cycles, a fixed point and a path whose source will be restored.
    constexpr std::array<std::size_t, 8> offsets{1, 0, 4, 3, 5, 2, 9, 6};
    for (std::size_t round = 0; round < 13; ++round) {
        const auto first = r.next_slot();
        CHECK(r.begin_draft() == status::ok);
        history draft;
        for (std::size_t i = 0; i < 12; ++i) {
            draft.emplace_back(r.row_bytes(), 100 + round * 12 + i);
            CHECK(r.append(draft.back().view()) == status::ok);
        }
        std::array<std::size_t, offsets.size()> slots{};
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i] = (first + offsets[i]) % r.window_size();
            reference.push_back(draft[offsets[i]]);
        }
        CHECK(r.compact_accepted_branch(slots) == status::ok);
        CHECK(!r.drafting() && r.draft_length() == 0);
        test::check_sequence(r, reference);
    }
    CHECK(r.begin_draft() == status::ok);
    CHECK(r.compact_accepted_branch({}) == status::ok);
    test::check_sequence(r, reference);
}
