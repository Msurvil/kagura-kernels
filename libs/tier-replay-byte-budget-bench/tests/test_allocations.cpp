#include "tier_replay/cache.hpp"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {
long long allocations = 0;
bool count_allocations = false;
}

void* operator new(std::size_t size) {
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        if (count_allocations) ++allocations;
        return p;
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        if (count_allocations) ++allocations;
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    tier_replay::LRU policy(100);
    policy.access({1, 10, 1.0}, 0);
    allocations = 0;
    count_allocations = true;
    const auto result = policy.access({1, 10, 1.0}, 1);
    count_allocations = false;
    assert(result.hit);
    assert(allocations == 0);

    tier_replay::SLRU slru(100); slru.access({1, 10, 1.0}, 0);
    tier_replay::ARC arc(100); arc.access({1, 10, 1.0}, 0);
    tier_replay::WTinyLFU tiny(100); tiny.access({1, 10, 1.0}, 0);
    const tier_replay::Trace trace{{1, 10, 1.0}};
    tier_replay::BeladyMIN belady(100, trace); belady.access({1, 10, 1.0}, 0);
    allocations = 0;
    count_allocations = true;
    assert(slru.access({1, 10, 1.0}, 1).hit);
    assert(arc.access({1, 10, 1.0}, 1).hit);
    assert(tiny.access({1, 10, 1.0}, 1).hit);
    assert(belady.access({1, 10, 1.0}, 1).hit);
    count_allocations = false;
    assert(allocations == 0);
    return 0;
}
