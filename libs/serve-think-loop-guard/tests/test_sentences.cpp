#include "check.hpp"
#include "think_loop/loop_guard.hpp"

#include <string>
#include <string_view>

int main() {
    using namespace think_loop;
    LoopGuard guard;
    // Each distinct ID models a different token piece, split within words.
    CHECK(!guard.observe_token(1, "Check the temp"));
    CHECK(!guard.observe_token(2, "erature of this sample.\r\n"));
    CHECK(!guard.observe_token(3, "CHECK the temperature of that sample!"));
    CHECK(!guard.observe_token(4, "Check temperature of this sample"));
    CHECK(guard.finish_text().reason == LoopReason::NearDuplicate);
    CHECK(!guard.finish_text());

    guard.reset();
    CHECK(!guard.observe_token(1, "Check the pressure of this sample\n"));
    CHECK(!guard.observe_token(2, "Check the new pressure of this sample\n"));
    CHECK(guard.observe_token(3, "Check the pressure of this sample?").reason ==
          LoopReason::NearDuplicate);
    guard.reset();
    CHECK(!guard.observe_token(1, "one two three four five. one two red four five."));
    CHECK(!guard.observe_token(2, "one two red blue five."));
    CHECK(!guard.observe_token(3, "one two red blue five. Short line.\n"));
    CHECK(!guard.observe_token(4, "one two red blue five."));

    LoopGuard pair({256, 2, 2, LoopAction::SoftPenalty});
    const auto hit = pair.observe_token(1, "a b c d e. A b c d e. different ending.");
    CHECK(hit.reason == LoopReason::NearDuplicate);
    CHECK(hit.action == LoopAction::SoftPenalty);
    CHECK(hit.period == 0);
    CHECK(!pair.observe_token(2, "a b c d e."));
    CHECK(!pair.observe_token(3, {}, ContentKind::Structured));
    CHECK(!pair.observe_token(4, "a b c d e."));
    CHECK(pair.observe_token(5, "a b c d e."));

    std::string line;
    for (std::size_t i = 0; i < LoopGuard::word_limit; ++i) {
        line += "word ";
    }
    pair.reset();
    CHECK(!pair.observe_token(1, line + "\n"));
    CHECK(pair.observe_token(2, line + "\n"));
    line += "extra\n";
    CHECK(!pair.observe_token(3, line));
    CHECK(!pair.observe_token(4, line));

    LoopGuard disabled({256, 2, 0});
    CHECK(!disabled.observe_token(1, "a b c d e. a b c d e. a b c d e."));
    CHECK(!disabled.finish_text());
    return 0;
}
