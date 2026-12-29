#include "test_support.hpp"

using namespace test;

int main() {
    // Every page in a rejected suffix goes back onto the stack in reverse order.
    for (std::size_t p = 1; p <= 9; ++p) {
        Manager mgr(config(p, 3));
        for (std::size_t prefix = 0; prefix <= 2 * p; ++prefix) {
            for (std::size_t keep = 1; keep <= 32; ++keep) {
                append_range(mgr, 0, 1, prefix);
                auto tx = mgr.begin_spec_verify(0, 31);
                tentative_range(tx, 1 + prefix, 32);
                const auto peak = (prefix + 32 + p - 1) / p;
                check_pool(mgr, peak);
                CHECK(tx.commit_accepted(keep - 1) == Status::ok);
                const auto live = (prefix + keep + p - 1) / p;
                check_pool(mgr, live);
                CHECK(!mgr.page_id(0, live));
                for (std::size_t i = 0; i < peak; ++i) {
                    CHECK(mgr.page_refcount(i) == (i < live ? 1u : 0u));
                }
                check_range(mgr, 0, 1, prefix + keep);
                append_range(mgr, 0, 500, 32 - keep);
                for (std::size_t i = 0; i < peak; ++i) CHECK(mgr.page_id(0, i) == i);
                CHECK(mgr.clear(0) == Status::ok);
                check_pool(mgr, 0);
            }
        }
    }

    Manager mgr(config(3, 5, 6));
    append_range(mgr, 0, 0, 7);
    CHECK(mgr.fork_sequence(0, 1) == Status::ok);
    check_pool(mgr, 4);
    check_range(mgr, 1, 0, 7);
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK(mgr.page_id(0, i) == mgr.page_id(1, i));
        CHECK(mgr.page_refcount(i) == 2);
    }
    CHECK(mgr.page_id(0, 2) != mgr.page_id(1, 2));
    auto tx = mgr.begin_spec_verify(1, 7);
    tentative_range(tx, 7, 8);
    check_pool(mgr, 6);
    CHECK(tx.commit_accepted(2) == Status::ok);
    check_pool(mgr, 5);
    append_range(mgr, 0, 100, 2);
    check_range(mgr, 1, 0, 10);
    CHECK(mgr.fork_sequence(0, 2) == Status::ok);
    check_pool(mgr, 5);
    CHECK(mgr.page_refcount(0) == 3);
    CHECK(mgr.clear(0) == Status::ok);
    CHECK(mgr.clear(2) == Status::ok);
    check_pool(mgr, 4);
    check_range(mgr, 1, 0, 10);
    CHECK(mgr.clear(1) == Status::ok);
    check_pool(mgr, 0);
}
