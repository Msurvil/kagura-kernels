#include "check.hpp"
#include <ngram/pipeline.hpp>

#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    size = size ? size : 1;
#ifdef _WIN32
    if (void* p = _aligned_malloc(size, a)) {
        return p;
    }
#else
    if (size <= std::numeric_limits<std::size_t>::max() - (a - 1)) {
        if (void* p = std::aligned_alloc(a, ((size + a - 1) / a) * a)) {
            return p;
        }
    }
#endif
    throw std::bad_alloc();
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

using namespace ngram;

struct Dispatch final : Pipeline {
    Tick delay{};
    void read(ReadWork w) noexcept override { CHECK(w.done.signal(delay)); }
    void stage(StageWork w) noexcept override { CHECK(w.done.signal(delay)); }
    void compute(ComputeWork w) noexcept override { CHECK(w.done.signal(delay)); }
};

void exercise(SyncBackend& backend, Tick delay) {
    TwoLayerPrefetchRing ring(backend, 7, 256);
    Dispatch dispatch;
    dispatch.delay = delay;
    const auto before = allocations.load();
    for (unsigned ahead = 0; ahead <= 2; ++ahead) {
        CHECK(run_pipeline(ring, dispatch, 0, 5000, ahead).occupied == 0);
        for (Layer i = 0; i < 1000; ++i) {
            auto job = ring.try_read(i).value();
            CHECK(ring.flush() == 1 && job.done.signal());
            ring.poll();
        }
    }
    CHECK(allocations.load() == before);
}

int main() {
    CpuBackend cpu;
    SimBackend sim;
    exercise(cpu, 0);
    exercise(sim, 6);
}
