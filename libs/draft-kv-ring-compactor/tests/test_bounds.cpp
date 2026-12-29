#include "support.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace {

template<class Exception, class Function>
void expect_error(Function f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

} // namespace

int main() {
    using namespace test;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    ::expect_error<std::invalid_argument>([] { ring r(0, 1, format::fp32, 1); });
    ::expect_error<std::invalid_argument>([] { ring r(2, 0, format::fp32, 1); });
    ::expect_error<std::invalid_argument>([] { ring r(2, 1, format::fp32, 0); });
    ::expect_error<std::invalid_argument>([] { ring r(2, 1, format::fp32, 3); });
    ::expect_error<std::invalid_argument>([] { ring r(2, 1, static_cast<format>(77), 1); });
    ::expect_error<std::length_error>([] { ring r(limit, 1, format::bf16, 1); });
    ::expect_error<std::length_error>([] { ring r(8, limit, format::fp32, 1); });
    ::expect_error<std::length_error>([] { ring r(8, limit / 8, format::fp16, 1); });
    ::expect_error<std::invalid_argument>([] { draft_kv::branch_plan p(0); });
    ::expect_error<std::length_error>([] { draft_kv::branch_plan p(limit); });

    draft_kv::branch_plan p(3);
    CHECK(p.build(0, 0, 0, {}) == status::invalid_layout);
    CHECK(p.build(3, 3, 0, {}) == status::invalid_layout);
    CHECK(p.build(1, 0, 2, {}) == status::invalid_layout);
    CHECK(p.build(6, 0, 4, {}) == status::invalid_layout);
    CHECK(p.build(limit, limit - 2, 3, std::array<std::size_t, 2>{0, limit - 1})
          == status::ok);
    CHECK(p.moves().size() == 3 && p.moves()[0].destination == limit);
    CHECK(p.build(6, 0, 1, std::array<std::size_t, 1>{limit}) == status::invalid_slot);
    CHECK(p.moves().empty());

    ring r(5, 7, format::fp16, 3);
    history committed;
    test::append_committed(r, committed, 9);
    auto provisional = committed;
    CHECK(!r.pos_of_slot(5) && !r.pos_of_slot(limit));
    CHECK(r.row(5).key.empty() && r.row(limit).value.empty());
    CHECK(r.rollback(0) == status::not_drafting);
    CHECK(r.compact_accepted_branch({}) == status::not_drafting);
    CHECK(r.begin_draft() == status::ok);
    const token wrong(15, 77);
    CHECK(r.append({wrong.key, committed[0].value}) == status::invalid_row);
    CHECK(r.append({committed[0].key, {}}) == status::invalid_row);
    CHECK(r.draft_length() == 0);
    for (int i = 0; i < 3; ++i) {
        provisional.emplace_back(r.row_bytes(), provisional.size());
        CHECK(r.append(provisional.back().view()) == status::ok);
    }
    CHECK(r.begin_draft() == status::already_drafting);
    CHECK(r.append(provisional.back().view()) == status::draft_full);
    CHECK(r.rollback(4) == status::invalid_length);
    CHECK(r.compact_accepted_branch(std::array<std::size_t, 4>{4, 0, 1, 2})
          == status::invalid_length);
    CHECK(r.compact_accepted_branch(std::array<std::size_t, 2>{0, 0})
          == status::duplicate_slot);
    CHECK(r.compact_accepted_branch(std::array<std::size_t, 2>{1, 3})
          == status::invalid_slot);
    CHECK(r.compact_accepted_branch(std::array<std::size_t, 2>{4, 5})
          == status::invalid_slot);
    CHECK(r.draft_length() == 3 && r.drafting());
    test::check_sequence(r, provisional);
    CHECK(r.compact_accepted_branch(std::array<std::size_t, 1>{1}) == status::ok);
    committed.push_back(provisional.back());
    test::check_sequence(r, committed);

    constexpr auto last = std::numeric_limits<ring::position>::max();
    ring end(2, 7, format::fp16, 2, last - 1);
    CHECK(end.begin_draft() == status::ok);
    CHECK(end.append(committed[0].view()) == status::ok);
    CHECK(end.append(committed[1].view()) == status::position_overflow);
    CHECK(end.next_position() == last && end.draft_length() == 1);
    CHECK(end.rollback(0) == status::ok);
    CHECK(end.append(committed[1].view()) == status::ok);
    CHECK(end.pos_of_slot(0) == last - 1);
    test::check_row(end.row(0), committed[1].view());
}
