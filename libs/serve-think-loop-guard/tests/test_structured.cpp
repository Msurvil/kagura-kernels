#include "check.hpp"
#include "think_loop/loop_guard.hpp"
#include "../fixtures/structured.hpp"

int main() {
    using namespace think_loop;
    LoopGuard guard;
    for (auto text : fixtures::structured) {
        guard.reset();
        CHECK(fixtures::count_hits(guard, text) == 0);
    }

    // Split line prefixes into separate tokens. The fence may span many lines.
    guard.reset();
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(!guard.observe_token(9, "`"));
    }
    CHECK(!guard.observe_token(10, "cpp\n"));
    for (unsigned i = 0; i < 10; ++i) {
        CHECK(!guard.observe_token(11, "step();\n"));
    }
    CHECK(!guard.observe_token(12, "```\n"));
    CHECK(!guard.observe_token(13, "  21"));
    CHECK(!guard.observe_token(14, "."));
    CHECK(!guard.observe_token(15, " "));
    CHECK(!guard.observe_token(16, "stack "));
    CHECK(!guard.observe_token(16, "stack "));
    CHECK(!guard.observe_token(17, "\n"));
    CHECK(!guard.observe_token(18, "again "));
    CHECK(guard.observe_token(18, "again ").period == 1);

    guard.reset();
    CHECK(!guard.observe_token(1, "| cell ", ContentKind::Prose));
    CHECK(guard.observe_token(1, "| cell ", ContentKind::Prose).period == 1);
    guard.reset();
    CHECK(!guard.observe_token(1, "3.14 "));
    CHECK(guard.observe_token(1, "3.14 ").period == 1);

    // Explicit structured spans can include inherently ambiguous repetitions.
    guard.reset();
    CHECK(!guard.observe_token(7, "A line before the example.\n"));
    for (unsigned i = 0; i < 1024; ++i) {
        CHECK(!guard.observe_token(7, "}\n", ContentKind::Structured));
        CHECK(!guard.observe_token(7, "| --- | --- | --- |\n", ContentKind::Structured));
        CHECK(!guard.observe_token(7, "Compute the sum of column two.\n",
                                   ContentKind::Structured));
    }
    CHECK(!guard.observe_token(7, "A line before the example.\n"));
    CHECK(!guard.observe_token(8, "A line before the example.\n"));
    CHECK(guard.observe_token(8).period == 1);

    guard.reset();
    CHECK(!guard.observe_token(1));
    CHECK(!guard.observe_token(2));
    CHECK(!guard.observe_token(3, {}, ContentKind::Structured));
    CHECK(!guard.observe_token(1));
    CHECK(!guard.observe_token(2));
    CHECK(!guard.observe_token(1));
    CHECK(guard.observe_token(2).period == 2);
    return 0;
}
