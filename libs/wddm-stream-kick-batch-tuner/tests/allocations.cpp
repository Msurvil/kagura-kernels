#include "wddm/simulator.hpp"
#include "wddm/workload.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto bytes = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(n ? n : 1, bytes)) return p;
#else
    void* p{};
    if (posix_memalign(&p, bytes, n ? n : 1) == 0) return p;
#endif
    throw std::bad_alloc();
}

void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    using namespace wddm;
    const auto baseline = allocations.load();
    Tuner tuner;
    std::array<Nanoseconds, layer_count> work{};
    std::array<KernelEvent, layer_count> trace{};
    std::array<float, 257> values{};
    for (std::size_t i = 0; i < 1'024; ++i) {
        work.fill(i + 1);
        const auto plan = tuner.next();
        const auto s = simulate(plan, {}, work, trace);
        tuner.observe(plan, s.time.wall_ns);
        reference(values);
        if (trace.back().finish_ns != s.last_finish_ns) return 1;
    }
    if (!tuner.best() || values.front() != 205.0f) return 1;
    return allocations.load() == baseline ? 0 : 1;
}
