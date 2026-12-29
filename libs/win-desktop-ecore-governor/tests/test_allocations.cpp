#include "check.hpp"
#include <ecore/governor.hpp>

#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    size = size == 0 ? 1 : size;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&ptr, alignment, size) != 0) {
            ptr = nullptr;
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    using namespace std::chrono_literals;
    ecore::DesktopCoreGovernor adaptive(ecore::Topology::synthetic(8, 12));
    const ecore::DesktopCoreGovernor native(ecore::Topology::detect());
    const auto before = test::allocations.load();
    CHECK(before > 0);

    for (int i = 0; i < 10000; ++i) {
        adaptive.report_jitter(3ms);
        CHECK(!adaptive.worker_active(15));
        CHECK(adaptive.wait_until_active(0));
        CHECK((adaptive.compute_mask() & adaptive.desktop_mask()).none());
        adaptive.report_jitter(0us);
        adaptive.report_jitter(0us);
        adaptive.report_jitter(0us);
        CHECK(adaptive.worker_active(15));
        CHECK(adaptive.worker_cpus()[15] == 15);
    }
    for (int i = 0; i < 32; ++i) {
        CHECK(native.pin_worker(0));
    }
    static_cast<void>(ecore::DesktopCoreGovernor::set_priority(ecore::Priority::background));
    adaptive.stop();
    CHECK(test::allocations.load() == before);
}
