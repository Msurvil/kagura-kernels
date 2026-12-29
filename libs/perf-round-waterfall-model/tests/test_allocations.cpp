#include "check.hpp"
#include "waterfall/projector.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations{};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    void* ptr = _aligned_malloc(size ? size : 1, a);
#else
    const auto padded = size ? ((size - 1) / a + 1) * a : a;
    void* ptr = padded < size ? nullptr : std::aligned_alloc(a, padded);
#endif
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void aligned_release(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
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
    using namespace waterfall;
    const auto before = allocations;
    double sum = 0.0;
    for (int i = 0; i < 256; ++i) {
        Round r(test::peaks);
        const auto cpu = r.add({Lane::CpuMoE, 2.0 + i * 0.01});
        const auto gpu = r.add({Lane::GpuCompute, 4.0, {3e9}}, {cpu});
        r.add({Lane::SyncTail, 0.2}, {cpu, gpu});
        const Change edits[]{RemoveEdge{cpu, gpu}, ScaleLane{Lane::GpuCompute, 0.5}};
        const Wave waves[]{{"Overlap", edits}};
        std::array<Row, 2> rows;
        std::array<Tornado, 2> rankings;
        WaterfallProjector projector(r);
        projector.project(waves, rows, rankings);
        sum += rows[1].saved_ms + rankings[1][0].width_ms();
    }
    test::check(sum > 0.0);
    test::check(allocations == before);
}
