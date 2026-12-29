#include "check.hpp"

#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate_bytes(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes == 0 ? 1 : bytes)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    bytes = bytes == 0 ? 1 : bytes;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(bytes, align);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (align - 1)) {
        throw std::bad_alloc{};
    }
    void* ptr = std::aligned_alloc(align, ((bytes + align - 1) / align) * align);
#endif
    if (ptr) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    ::operator delete(::operator new(1));
    CHECK(allocations != 0);
    const auto config = test::tiered_config();
    draft_accept::AdaptiveWidthTuner tuner(config);
    const auto before = allocations;
    double total = 0.0;
    for (std::size_t i = 0; i < 100000; ++i) {
        const auto timing = test::timing(config.tracker, tuner.width());
        if (i % 4 == 0) {
            CHECK(tuner.observe_prefix(timing, i % timing.width));
        } else {
            CHECK(tuner.observe(timing, test::profile(i % 80 < 40 ? 0.85 : 0.15)));
        }
        total += tuner.tracker().predict()[tuner.width() - 1].tokens_per_ms;
    }
    CHECK(total > 0.0);
    CHECK(allocations == before);
}
