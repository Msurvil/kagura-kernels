#include "test.hpp"
#include <atomic>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> allocations{0};
std::atomic<bool> tracking{false};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (tracking.load()) ++allocations;
    if (!n) n = 1;
    void* p;
#ifdef _WIN32
    p = alignment ? _aligned_malloc(n, alignment) : std::malloc(n);
#else
    p = alignment ? std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment)
                  : std::malloc(n);
#endif
    if (!p) throw std::bad_alloc();
    return p;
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
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    for (unsigned threads : {1u, 3u}) {
        kquant::Engine engine(threads);
        test::formats([&]<class W> {
            for (unsigned m = 1; m <= 8; ++m) {
                sample::Data<W> d({7, 5376, m});
                test::backends([&](auto b) {
                    tracking = true;
                    for (int i = 0; i < 3; ++i) d.run(engine, b);
                    tracking = false;
                    CHECK(allocations == 0);
                });
            }
        });
    }
}
