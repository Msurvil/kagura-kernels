#include "support.hpp"

int main() {
    using namespace test;
    constexpr auto first = (std::uint64_t{1} << 48) + 29;
    ring r(5, 3, format::bf16, 4, first);
    CHECK(r.window_size() == 5 && r.max_draft() == 4 && r.head_dim() == 3);
    CHECK(r.storage_format() == format::bf16 && r.row_bytes() == 6);
    CHECK(!r.drafting() && r.draft_length() == 0);
    history reference;
    test::check_sequence(r, reference, first);
    for (int i = 0; i < 23; ++i) {
        test::append_committed(r, reference, 1);
        test::check_sequence(r, reference, first);
    }

    ring one(1, 19, format::fp32, 1);
    const token original(one.row_bytes(), 88);
    CHECK(one.append(original.view()) == status::ok);
    CHECK(one.append(one.row(0)) == status::ok);
    test::check_row(one.row(0), original.view());
    CHECK(one.begin_draft() == status::ok);
    CHECK(one.append({one.row(0).value, one.row(0).key}) == status::ok);
    test::check_row(one.row(0), {original.value, original.key});
    CHECK(one.rollback(0) == status::ok);
    CHECK(one.pos_of_slot(0) == 1);
    test::check_row(one.row(0), original.view());
}
