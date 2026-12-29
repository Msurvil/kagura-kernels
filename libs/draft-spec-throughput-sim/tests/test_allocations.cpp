#include "check.hpp"
#include "spec_sim/optimizer.hpp"
#include "spec_sim/simulate.hpp"

#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++test::allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(size ? size : 1, a);
#else
    const auto n = size ? size : 1;
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
    void* p = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    const auto grid = spec_sim::enumerate_trees();
    CHECK(test::allocations > 0);
    const spec_sim::VerifyLatency verify[]{{100}, {100, 1}, {105, 1}, {125, 3}, {130, 2}};
    const spec_sim::DraftLatency draft[]{{50}, {25, 5}, {15, 3}};
    const spec_sim::Hardware hw{{1000, 0, 0, 10, 10}, verify, draft, spec_sim::VerifyAxis::width};
    const auto before = test::allocations;
    const spec_sim::Model model(hw, {0.9, 0.6, 0.8, 0.7, 0.6, 0.3, 0.5, 0.2});
    const auto plan = spec_sim::optimize(model, grid).best;
    CHECK(plan.tree.depth() > 0);
    const auto s = plan.allocation.draft_slots;
    CHECK(model.evaluate(plan.tree, s)->tokens_per_second == plan.tokens_per_second);
    CHECK(spec_sim::best_at_slots(model, grid, s)->tree == plan.tree);
    CHECK(spec_sim::simulate(model, plan.tree, s, 100'000, 93).cycles > 0);
    CHECK(test::allocations == before);
}
