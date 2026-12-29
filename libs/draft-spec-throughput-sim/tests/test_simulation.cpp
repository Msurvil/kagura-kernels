#include "check.hpp"
#include "spec_sim/simulate.hpp"

int main() {
    const spec_sim::VerifyLatency verify[]{{100}, {101}, {102}, {103}, {104, 5}};
    const spec_sim::DraftLatency draft[]{{10, 2}, {6, 1}};
    const spec_sim::Hardware hw{{100, 0, 0, 10, 10}, verify, draft};
    const spec_sim::Model perfect(hw, {1, 1});
    const spec_sim::Tree tree{2, 1};
    const auto partial = spec_sim::simulate(perfect, tree, 1, 7, 7);
    CHECK(partial.tokens == 7 && partial.cycles == 3);
    CHECK(partial.elapsed_us == 3 * (109 + 7 + 7));
    CHECK(check::near(partial.tokens_per_second, 7e6 / 369));
    const auto ar = spec_sim::simulate(perfect, {}, 0, 100, 7);
    CHECK(ar.cycles == 100 && ar.elapsed_us == 10000);
    CHECK(ar.tokens_per_second == perfect.baseline().tokens_per_second);

    const spec_sim::Model reject(hw, {0, 1});
    const auto rejected = spec_sim::simulate(reject, tree, 0, 4, 0);
    CHECK(rejected.cycles == 4 && rejected.elapsed_us == 4 * (104 + 24));
    const spec_sim::Model mixed(hw, {0.55, 0.16});
    const auto a = spec_sim::simulate(mixed, tree, 0, 12345, 91);
    const auto b = spec_sim::simulate(mixed, tree, 0, 12345, 91);
    const auto c = spec_sim::simulate(mixed, tree, 0, 12345, 92);
    CHECK(a.cycles == b.cycles && a.elapsed_us == b.elapsed_us);
    CHECK(a.cycles != c.cycles);
    CHECK(check::throws([&] { (void)spec_sim::simulate(mixed, tree, 0, 0, 7); }));
    CHECK(check::throws([&] { (void)spec_sim::simulate(mixed, tree, 2, 1, 7); }));
}
