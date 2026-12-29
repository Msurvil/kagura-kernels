#include "spec_suffix/hybrid_draft_router.hpp"
#include "support.hpp"

#include <array>
#include <limits>
#include <stdexcept>

using namespace checks;

int main() {
    auto noop = [](auto, auto, auto) { return std::size_t{0}; };
    expect_throw<std::invalid_argument>([] { HybridDraftRouter router({}, {}); });
    for (double score : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        RouterConfig config;
        config.min_confidence = score;
        expect_throw<std::invalid_argument>([&] { HybridDraftRouter router(config, noop); });
    }
    for (double cost : {-1.0, std::numeric_limits<double>::infinity()}) {
        RouterConfig config;
        config.neural_us_per_token = cost;
        expect_throw<std::invalid_argument>([&] { HybridDraftRouter router(config, noop); });
    }
    expect_throw<std::invalid_argument>([&] { HybridDraftRouter router({0, 1}, noop); });
    expect_throw<std::invalid_argument>([&] { HybridDraftRouter router({4, 3}, noop); });

    SuffixAutomaton sam(3);
    std::array<Token, 4> out{};
    std::size_t attempt = 0;
    HybridDraftRouter router({}, [&](auto history, auto prefix, auto destination) -> std::size_t {
        CHECK(history.empty());
        CHECK(prefix.empty());
        ++attempt;
        if (attempt == 1) {
            expect_throw<std::logic_error>([&] { (void)router.draft(sam, out); });
            expect_throw<std::logic_error>([&] { router.finish(0, 0); });
            return destination.size() + 1;
        }
        if (attempt == 2) {
            throw std::runtime_error("callback failure");
        }
        destination.front() = 92;
        return 1;
    });
    expect_throw<std::logic_error>([&] { router.finish(0, 0); });
    expect_throw<std::length_error>([&] { (void)router.draft(sam, out); });
    expect_throw<std::runtime_error>([&] { (void)router.draft(sam, out); });
    CHECK(router.telemetry().rounds == 0);
    const auto draft = router.draft(sam, out);
    CHECK(same(draft.tokens, {92}));
    expect_throw<std::logic_error>([&] { (void)router.draft(sam, out); });
    expect_throw<std::invalid_argument>([&] { router.finish(2, 2); });
    expect_throw<std::invalid_argument>([&] { router.finish(1, 0); });
    router.finish(1, 2);
    expect_throw<std::logic_error>([&] { router.finish(1, 1); });
    CHECK(router.telemetry().rounds == 1);
    CHECK(router.telemetry().saved_us == 0.0);

    HybridDraftRouter silent({}, noop);
    const auto empty = silent.draft(sam, out);
    CHECK(empty.tokens.empty());
    CHECK(empty.source == Source::none);
    silent.finish(0, 1);
    CHECK(silent.telemetry().neural.rounds == 0);
}
