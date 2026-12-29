#include "test.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<bool> tracking{false};
std::atomic<std::size_t> allocations{0};

void record() {
    if (tracking.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);
}
} // namespace

void* operator new(std::size_t n) {
    record();
    if (auto* p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t align) {
    record();
    const auto alignment = static_cast<std::size_t>(align);
#ifdef _WIN32
    auto* p = _aligned_malloc(n == 0 ? 1 : n, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, n == 0 ? 1 : n) != 0) p = nullptr;
#endif
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

namespace test {
void run() {
    RowRepacker engine(32768);
    Memory c(pattern(512 * 509)), s(pattern(16 * 509));
    Memory packed, x, y;
    Data scratch(8192);
    auto perform = [&] {
        engine.pack({c}, {s}, packed, {509, 512});
        RowReader reader(packed);
        reader.verify(scratch);
        for (std::size_t i = 0; i < 509; ++i)
            (void)reader.read_row((i * 37) % 509, scratch);
        engine.unpack(packed, x, y);
    };
    perform(); // Provision mock sinks before counting both threads.
    tracking = true;
    for (int i = 0; i < 4; ++i) perform();
    tracking = false;
    CHECK(allocations == 0);
    CHECK(c.data == x.data && s.data == y.data);
}
} // namespace test
