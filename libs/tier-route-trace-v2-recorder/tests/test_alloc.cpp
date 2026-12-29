#include "tier_route_trace/trv2.hpp"
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>

static std::atomic<std::uint64_t> allocations{0};
void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace tier_route_trace;

int main() {
    MemorySink sink;
    TraceRecorder recorder(Metadata{1, 8, 2, 0}, sink, 256, 64);
    const std::uint32_t ids[] = {1, 2};
    const float weights[] = {0.25f, 0.75f};
    recorder.flush();
    const auto before = allocations.load(std::memory_order_relaxed);
    assert(recorder.record_event(Phase::decode, 1, 0, 0, ids, weights));
    const auto after = allocations.load(std::memory_order_relaxed);
    assert(after == before);
    recorder.stop();
    return 0;
}
