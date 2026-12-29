#include "support.hpp"

int main() {
    using namespace test;
    constexpr std::uint64_t origin = 900000000000ULL;
    for (const std::size_t w : {1U, 3U, 8U}) {
        for (std::size_t initial = 0; initial <= 2 * w; ++initial) {
            for (std::size_t keep = 0; keep <= w; ++keep) {
                for (bool branch : {false, true}) {
                    ring r(w, 9, format::bf16, w, origin);
                    history reference;
                    test::append_committed(r, reference, initial);
                    CHECK(r.begin_draft() == status::ok);
                    history draft;
                    std::vector<std::size_t> slots;
                    for (std::size_t i = 0; i < w; ++i) {
                        draft.emplace_back(r.row_bytes(), i + 999);
                        slots.push_back(r.next_slot());
                        CHECK(r.append(draft.back().view()) == status::ok);
                    }
                    if (branch) {
                        std::reverse(slots.begin(), slots.end());
                        std::reverse(draft.begin(), draft.end());
                        CHECK(r.compact_accepted_branch(std::span(slots).first(keep))
                              == status::ok);
                    } else {
                        CHECK(r.rollback(keep) == status::ok);
                    }
                    for (std::size_t i = 0; i < keep; ++i) {
                        reference.push_back(draft[i]);
                    }
                    test::check_sequence(r, reference, origin);
                    test::append_committed(r, reference, w + 1);
                    test::check_sequence(r, reference, origin);
                }
            }
        }
    }
}
