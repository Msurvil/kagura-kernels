#include "check.hpp"
#include "prom_metrics/inference.hpp"

#include <cstdlib>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    size = size ? size : 1;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(size, align);
#else
    if (size > std::numeric_limits<std::size_t>::max() - align + 1) {
        throw std::bad_alloc();
    }
    void* ptr = std::aligned_alloc(align, ((size + align - 1) / align) * align);
#endif
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }

int main() {
    using namespace prom_metrics;
    Registry registry;
    InferenceMetrics metrics(registry, {{"model", "a long model name which needs storage"}}, 11);
    const auto before = allocations.load();
    test::check(before > 0);
    for (int i = 0; i < 100000; ++i) {
        metrics.requests.inc();
        metrics.active_requests.add(1);
        metrics.queue_depth.set(i);
        metrics.kv_hit_ratio.set(0.5);
        metrics.vram_bytes.set(10000000);
        test::check(metrics.ttft.observe(std::chrono::microseconds(i)));
        test::check(metrics.tpot.observe(std::chrono::microseconds(i % 200)));
    }
    test::check(allocations.load() == before);
    test::check(metrics.ttft.histogram.count() == 100000);
    test::check(metrics.requests.value() == 100000);
    // A reused output buffer also suffices for an unchanged scrape.
    std::string text;
    registry.render_prometheus(text);
    const auto warmed = allocations.load();
    registry.render_prometheus(text);
    test::check(allocations.load() == warmed);
}
