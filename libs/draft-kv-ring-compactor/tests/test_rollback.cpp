#include "support.hpp"

int main() {
    using namespace test;
    for (std::size_t keep = 0; keep <= 7; ++keep) {
        ring r(9, 33, format::fp16, 7);
        history reference;
        test::append_committed(r, reference, 2);
        CHECK(r.begin_draft() == status::ok);
        CHECK(r.rollback(0) == status::ok);
        test::check_sequence(r, reference);

        CHECK(r.begin_draft() == status::ok);
        for (std::size_t i = 0; i < 7; ++i) {
            const token t(r.row_bytes(), i + 1000);
            CHECK(r.append(t.view()) == status::ok);
            CHECK(r.drafting() && r.draft_length() == i + 1);
            CHECK(r.pos_of_slot(i + 2) == i + 2);
            if (i < keep) {
                reference.push_back(t);
            }
        }
        CHECK(r.next_slot() == 0);
        CHECK(r.rollback(keep) == status::ok);
        CHECK(!r.drafting() && r.draft_length() == 0);
        test::check_sequence(r, reference);
        test::append_committed(r, reference, 3);
        test::check_sequence(r, reference);
    }
}
