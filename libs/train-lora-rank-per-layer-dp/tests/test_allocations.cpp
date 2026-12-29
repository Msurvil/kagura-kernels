#include "check.hpp"
#include "rank_dp/allocator.hpp"

#include <new>
#include <utility>

namespace {
std::size_t calls = 0;
}

void* operator new(std::size_t bytes) {
    ++calls;
    if (auto* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

int main() {
    using namespace rank_dp;
    std::vector<Module> modules;
    for (std::uint64_t i = 0; i < 35; ++i) {
        modules.push_back({std::to_string(i), 128, 64 * (1 + i % 3),
                           {24, 12, 6, 3, 1, 0}, 1 + i % 4});
    }
    Allocator solver(std::move(modules));
    Allocation out;
    out.ranks.resize(solver.modules().size());
    const Budget budget{Unit::bytes, 256 * 256};
    solver.prepare_exact(budget);
    const auto before = calls;
    for (int i = 0; i < 20; ++i) {
        solver.uniform(budget, out);
        CHECK(out.cost.bytes <= budget.limit);
        solver.greedy(budget, out);
        CHECK(out.cost.bytes <= budget.limit);
        solver.exact(budget, out);
        CHECK(out.cost.bytes <= budget.limit);
    }
    CHECK(calls == before);
}
