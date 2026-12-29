#include "test_support.hpp"

#include <type_traits>
#include <utility>

using namespace test;

int main() {
    static_assert(!std::is_copy_constructible_v<spec_kv::Transaction>);
    static_assert(std::is_nothrow_move_constructible_v<spec_kv::Transaction>);
    Manager mgr(config());
    check_range(mgr, 0, 0, 0);
    append_range(mgr, 0, 0, 3);

    auto tx = mgr.begin_spec_verify(0, 5);
    CHECK(tx && tx.status() == Status::ok);
    check_pool(mgr, 1, 2);
    tentative_range(tx, 3, 3);
    check_range(mgr, 0, 0, 6);
    CHECK(tx.commit_accepted(1) == Status::batch_incomplete);
    tentative_range(tx, 6, 3);
    CHECK(tx.append_tentative(row(9).view()) == Status::batch_full);
    CHECK(tx.commit_accepted(6) == Status::invalid_accept_count);
    check_range(mgr, 0, 0, 9);
    CHECK(tx.commit_accepted(0) == Status::ok);
    CHECK(!tx && tx.status() == Status::inactive);
    CHECK(tx.abort() == Status::inactive);
    CHECK(tx.commit_accepted(0) == Status::inactive);
    CHECK(tx.append_tentative(row(9).view()) == Status::inactive);
    check_range(mgr, 0, 0, 4);
    check_pool(mgr, 1);

    auto zero = mgr.begin_spec_verify(0, 0);
    tentative_range(zero, 4, 1);
    CHECK(zero.commit_accepted(0) == Status::ok);
    auto full = mgr.begin_spec_verify(0, 3);
    tentative_range(full, 5, 4);
    CHECK(full.commit_accepted(3) == Status::ok);
    check_range(mgr, 0, 0, 9);

    const auto before = mgr.cursor(0);
    {
        auto original = mgr.begin_spec_verify(0, 31);
        tentative_range(original, 500, 17);
        auto moved = std::move(original);
        CHECK(!original && original.abort() == Status::inactive);
        CHECK(moved);
        check_pool(mgr, 7, 4);
    }
    CHECK(mgr.cursor(0) == before);
    check_pool(mgr, 3);
    check_range(mgr, 0, 0, 9);
    auto empty = mgr.begin_spec_verify(0, 31);
    CHECK(empty.abort() == Status::ok);
    check_pool(mgr, 3);
    auto cancelled = mgr.begin_spec_verify(0, 31);
    tentative_range(cancelled, 100, 32);
    CHECK(cancelled.abort() == Status::ok);
    check_range(mgr, 0, 0, 9);
    check_pool(mgr, 3);
}
