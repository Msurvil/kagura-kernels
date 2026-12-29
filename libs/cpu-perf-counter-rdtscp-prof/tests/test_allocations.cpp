#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};
}

void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* ptr = std::malloc(size ? size : 1)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(size ? size : 1, a);
#else
    void* ptr = std::aligned_alloc(a, size ? ((size - 1) / a + 1) * a : a);
#endif
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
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
    using Profiler = rdtscp_prof::CycleProfiler<2>;
    auto& local = Profiler::local();
    const auto before = allocations.load();
    Profiler merged;
    const auto root = local.add_bucket("root");
    const auto child = local.add_bucket("child", root);
    {
        auto steps = local.sequence();
        for (std::uint64_t i = 0; i < 100000; ++i) {
            const auto event = steps.scope(root);
            const auto scope = local.scope(root);
            CHECK(local.record_ticks(child, i));
        }
    }
    CHECK(merged.merge(local));
    CHECK(merged.row(root).count == 200000);
    CHECK(merged.row(child).p99_us > 0);
    local.reset();
    CHECK(allocations.load() == before);
}
