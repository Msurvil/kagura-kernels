#include "test_support.hpp"

using namespace test;

int main() {
    Manager mgr(config(2, 3, 7));
    append_range(mgr, 0, 0, 3);
    append_range(mgr, 1, 100, 1);
    auto a = mgr.begin_spec_verify(0, 4);
    auto b = mgr.begin_spec_verify(1, 4);
    CHECK(a && b);
    check_pool(mgr, 3, 4);
    CHECK(mgr.begin_spec_verify(0, 0).status() == Status::busy);
    CHECK(mgr.append(0, row(1).view()) == Status::busy);
    CHECK(mgr.clear(1) == Status::busy);
    CHECK(mgr.fork_sequence(0, 2) == Status::busy);
    CHECK(mgr.fork_sequence(2, 1) == Status::busy);
    CHECK(mgr.append(2, row(200).view()) == Status::out_of_pages);
    auto failed = mgr.begin_spec_verify(2, 0);
    CHECK(!failed && failed.status() == Status::out_of_pages);
    CHECK(failed.abort() == Status::out_of_pages);
    check_pool(mgr, 3, 4);

    for (std::size_t i = 0; i < 5; ++i) {
        tentative_range(a, 3 + i, 1);
        tentative_range(b, 101 + i, 1);
        CHECK(mgr.check_invariants());
    }
    check_pool(mgr, 7);
    CHECK(b.commit_accepted(0) == Status::ok);
    check_pool(mgr, 5);
    check_range(mgr, 1, 100, 2);

    // Reuse B's released pages while A still has a live undo log.
    append_range(mgr, 2, 200, 3);
    CHECK(a.commit_accepted(1) == Status::ok);
    check_pool(mgr, 6);
    check_range(mgr, 0, 0, 5);
    check_range(mgr, 2, 200, 3);

    auto last = mgr.begin_spec_verify(2, 2);
    CHECK(last);
    check_pool(mgr, 6, 1);
    append_range(mgr, 0, 5, 1); // Existing private tail needs no free page.
    CHECK(mgr.append(0, row(6).view()) == Status::out_of_pages);
    tentative_range(last, 203, 1);
    CHECK(last.abort() == Status::ok);
    check_pool(mgr, 6);
    append_range(mgr, 0, 6, 1);
    check_pool(mgr, 7);
    CHECK(mgr.clear(1) == Status::ok);
    append_range(mgr, 0, 7, 2);
    check_pool(mgr, 7);
    CHECK(mgr.fork_sequence(0, 1) == Status::out_of_pages);
    check_range(mgr, 1, 0, 0);
    check_range(mgr, 0, 0, 9);
    check_range(mgr, 2, 200, 3);
    append_range(mgr, 0, 9, 1);
    CHECK(mgr.fork_sequence(0, 1) == Status::ok);
    check_range(mgr, 1, 0, 10);
    check_pool(mgr, 7);
}
