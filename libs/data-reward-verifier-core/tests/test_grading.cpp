#include "check.hpp"

#include <limits>

int main() {
    using reward_core::better;
    using reward_core::grade_code;
    constexpr auto all = "100% tests passed, 0 tests failed out of 10";
    constexpr auto mixed = "<testsuite tests='10' failures='2' errors='1' skipped='1'/>";
    constexpr reward_core::Policy policy{100.0, 0.2, 0.03, 0.04};
    CHECK(grade_code(all).reward == 1.0);
    CHECK(grade_code("not ok").reward == 0.0);
    CHECK(grade_code("ok # SKIP").reward == 0.0);
    CHECK(grade_code("ok\nnot ok\nok # SKIP\nnot ok # TODO").reward == 0.25);
    CHECK(tests::close(grade_code(mixed).reward, 0.6));
    CHECK(tests::close(grade_code(mixed, {150, 2, 3}, policy).reward, 0.32));
    CHECK(tests::close(grade_code(all, {100}, policy).reward, 1.0));
    CHECK(tests::close(grade_code(all, {150}, policy).reward, 0.9));
    CHECK(tests::close(grade_code(all, {200}, policy).reward, 0.8));
    CHECK(tests::close(grade_code(all, {50000}, policy).reward, 0.8));
    CHECK(tests::close(grade_code(all, {50000, 1, 1}).reward, 0.93));
    CHECK(grade_code(all, {100, 0xffffffffU, 0xffffffffU}, policy).reward == 0);
    constexpr auto max = std::numeric_limits<double>::max();
    constexpr auto min = std::numeric_limits<double>::min();
    CHECK(tests::close(grade_code(all, {max}, {min}).reward, 0.9));
    CHECK(grade_code(all, {max}, {max}).reward == 1.0);
    for (double bad : {-1.0, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        const auto result = grade_code(all, {bad});
        CHECK(result.error == reward_core::CodeError::invalid_constraints && result.reward == 0);
        CHECK(!grade_code(all, {}, {bad}));
        CHECK(!grade_code(all, {}, {0, bad}));
        CHECK(!grade_code(all, {}, {0, 0, bad}));
        CHECK(!grade_code(all, {}, {0, 0, 0, bad}));
    }
    CHECK(!grade_code(all, {}, {0, 1.001}));
    CHECK(!grade_code(all, {}, {0, 0, 2}));
    CHECK(!grade_code(all, {}, {0, 0, 0, 2}));

    CHECK(better(grade_code("not ok"), grade_code("invalid")));
    CHECK(!better(grade_code("invalid"), grade_code("not ok")));
    CHECK(better(grade_code("ok"), grade_code(mixed)));
    CHECK(better(grade_code(all), grade_code("ok")));
    CHECK(better(grade_code(all, {2}), grade_code(all, {3})));
    CHECK(better(grade_code("ok\nok # SKIP"), grade_code("ok\nnot ok")));
    CHECK(better(grade_code("ok", {2, 100}), grade_code("not ok")));
    constexpr reward_core::Policy no_penalties{0, 0, 0, 0};
    CHECK(better(grade_code(all, {10, 5}, no_penalties), grade_code(all, {2, 6}, no_penalties)));
    CHECK(better(grade_code(all, {10, 5}, no_penalties), grade_code(all, {1, 1, 1}, no_penalties)));
    CHECK(!better(grade_code("ok"), grade_code("ok")));
    CHECK(!better(grade_code("bad"), grade_code("bad")));
}
