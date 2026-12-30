#include "check.hpp"

#include <limits>

int main() {
    const std::array nodes{A::row, A::column};
    const glp::Edge invalid[]{{0, 0, 1}, {1, 0, 1}, {0, 2, 1}, {3, 4, 1}};
    for (auto edge : invalid) {
        CHECK(::test::throws<std::invalid_argument>([&] {
            glp::Plan plan(nodes, std::array{edge});
        }));
    }
    for (int mask : {0, 8, 255}) {
        CHECK(::test::throws<std::invalid_argument>([&] {
            glp::Plan plan(std::array{static_cast<A>(mask)}, {});
        }));
    }
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    const glp::Edge extreme[]{{0, 1, limit - 1}, {0, 1, 1}};
    const glp::Plan plan(nodes, extreme);
    glp::Workspace work(plan);
    std::array<L, 2> out{};
    CHECK(plan.solve(out, work, O::bytes) == glp::Cost{2, limit});
    CHECK(plan.solve(out, work) == glp::Cost{2, limit});
    const glp::Edge overflow[]{{0, 1, limit}, {0, 1, 1}};
    CHECK(::test::throws<std::overflow_error>([&] { glp::Plan bad(nodes, overflow); }));

    CHECK(::test::throws<std::invalid_argument>([&] {
        (void)plan.solve(out, work, static_cast<O>(42));
    }));
    CHECK(::test::throws<std::invalid_argument>([&] { (void)plan.solve({}, work); }));
    std::array<L, 3> extra{};
    CHECK(::test::throws<std::invalid_argument>([&] { (void)plan.solve(extra, work); }));
    return 0;
}
