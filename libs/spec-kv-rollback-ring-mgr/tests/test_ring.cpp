#include "test_support.hpp"

using namespace test;

int main() {
    // Sweep all head positions, both filling and full, and every possible accepted prefix.
    for (std::size_t w = 1; w <= 8; ++w) {
        Manager mgr(config(3, w));
        for (std::size_t prefix = 0; prefix <= 2 * w; ++prefix) {
            for (std::size_t accepted = 0; accepted <= 31; ++accepted) {
                CHECK(mgr.clear(0) == Status::ok);
                append_range(mgr, 0, 100, prefix);
                auto tx = mgr.begin_spec_verify(0, 31);
                tentative_range(tx, 100 + prefix, 32);
                check_range(mgr, 0, 100, prefix + 32);
                CHECK(tx.commit_accepted(accepted) == Status::ok);
                check_range(mgr, 0, 100, prefix + accepted + 1);
                // Continue with different values to expose stale entries after another wrap.
                const auto next = 100 + prefix + accepted + 1;
                auto retry = mgr.begin_spec_verify(0, 15);
                tentative_range(retry, 9000, 16);
                CHECK(retry.abort() == Status::ok);
                append_range(mgr, 0, next, w + 1);
                check_range(mgr, 0, 100, prefix + accepted + w + 2);
            }
        }
    }

    Manager mgr(config(4, 2));
    append_range(mgr, 0, 40, 2);
    auto tx = mgr.begin_spec_verify(0, 1);
    CHECK(tx.append_tentative({mgr.latent_at(0, 0), mgr.window_at(0, 0)}) == Status::ok);
    tentative_range(tx, 100, 1);
    CHECK(tx.commit_accepted(0) == Status::ok);
    CHECK(same(mgr.latent_at(0, 2), row(40).view().latent));
    CHECK(same(mgr.window_at(0, 0), row(41).view().window));
    CHECK(same(mgr.window_at(0, 1), row(40).view().window));
}
