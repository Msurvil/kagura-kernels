#include "check.hpp"
#include "grad_ckpt/sweep.hpp"

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* data = std::malloc(bytes == 0 ? 1 : bytes)) {
        return data;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* data) noexcept { std::free(data); }
void operator delete[](void* data) noexcept { std::free(data); }
void operator delete(void* data, std::size_t) noexcept { std::free(data); }
void operator delete[](void* data, std::size_t) noexcept { std::free(data); }

int main() {
    using namespace grad_ckpt;
    std::array<Layer, 40> layers{};
    std::array<Action, layers.size()> plan{};
    std::array<Metrics, 256> points{};
    layers.fill({5000, 9000, 131072, 16384, 0});
    Workspace workspace(32768);
    const Problem problem{layers, 3 * GiB, GiB};
    const auto before = allocations;
    CHECK(before > 0);
    CHECK(scale_per_token(layers, 2048, 1, layers) == Status::ok);
    for (int i = 0; i < 4; ++i) {
        CHECK(solve_full(problem, plan));
        CHECK(solve_uniform({layers, 24 * GiB}, 4, plan));
        CHECK(solve_exact(problem, plan, workspace));
        CHECK(simulate(problem, plan));
    }
    CHECK(pareto_curve(problem, plan, workspace, points).status == Status::ok);
    CHECK(allocations == before);
}
