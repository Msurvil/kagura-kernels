#include "test.hpp"

int main() {
    dr::Sampler sampler(3);
    std::mt19937_64 engine(10);
    const std::array<dr::Token, 3> proposals{0, 1, 2};
    const std::array draft{
        test::row({1, 0, 0}), test::row({0, 1, 0}), test::row({0, 0, 1})
    };
    std::array target{draft[0], test::row({0, 0, 1}), draft[2], test::row({0, 1, 0})};
    auto expected = engine;
    expected.discard(3);
    CHECK(sampler.verify(proposals, draft, target, engine) == dr::Verification{1, 2});
    CHECK(engine == expected);
    target[1] = draft[1];
    for (int i = 0; i < 1000; ++i) {
        CHECK(sampler.verify(proposals, draft, target, engine) == dr::Verification{3, 1});
    }
    // Off-support proposals never trigger a division by zero, including 0/0.
    CHECK(sampler.verify(std::array<dr::Token, 3>{1, 0, 2}, draft, target, engine).accepted == 3);
    target[0] = test::row({0, 1, 0});
    CHECK(sampler.verify(std::array<dr::Token, 3>{1, 1, 2}, draft, target, engine).accepted == 3);
    CHECK(sampler.verify(proposals, draft, target, engine) == dr::Verification{0, 1});

    // A ratio of 1/4 with more than one residual outcome. Check each RNG
    // decision independently, including the choice of the K+1 target row.
    const std::array<dr::Token, 1> proposal{0};
    const std::array q{test::row({1, 0, 0})};
    const std::array p{test::row({2, 3, 3}), test::row({2, 1, 1})};
    for (int i = 0; i < 10000; ++i) {
        auto oracle = engine;
        const bool accept = dr::uniform01(oracle) < 0.25;
        const double u = dr::uniform01(oracle);
        const dr::Token bonus = accept ? (u < 0.5 ? 0 : u < 0.75 ? 1 : 2) : (u < 0.5 ? 1 : 2);
        CHECK(sampler.verify(proposal, q, p, engine) == dr::Verification{accept, bonus});
        CHECK(engine == oracle);
    }
    CHECK(sampler.verify({}, {}, std::span(p).first(1), engine).accepted == 0);

    // Construct a boundary where rounding p/q down to u would falsely reject.
    const std::array fractional{test::row({0.75, 0.25, 0})};
    bool found = false;
    for (int i = 0; i < 256 && !found; ++i) {
        auto replay = engine;
        const double u = dr::uniform01(engine);
        const double x = u * 0.75;
        if (x / 0.75 == u && std::fma(-u, 0.75, x) > 0.0) {
            const std::array boundary{test::row({x, 1 - x, 0}), q[0]};
            CHECK(sampler.verify(proposal, fractional, boundary, replay).accepted == 1);
            found = true;
        }
    }
    CHECK(found);

    // The only positive difference was rounded away in the dominant bin.
    const std::array almost{test::row({1, 1e-30, 0})};
    const std::array unit{q[0], q[0]};
    CHECK(sampler.verify(std::array<dr::Token, 1>{1}, almost, unit, engine)
          == dr::Verification{0, 0});
}
