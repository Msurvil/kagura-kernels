#include "check.hpp"

#include <cstddef>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* ptr = std::malloc(bytes == 0 ? 1 : bytes)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto unit = static_cast<std::size_t>(align);
#ifdef _WIN32
    auto* ptr = _aligned_malloc(bytes == 0 ? 1 : bytes, unit);
#else
    const auto units = bytes == 0 ? 1 : 1 + (bytes - 1) / unit;
    if (units > (std::numeric_limits<std::size_t>::max)() / unit) {
        throw std::bad_alloc{};
    }
    auto* ptr = std::aligned_alloc(unit, units * unit);
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    vt::Config c;
    c.thumbnail = vt::Thumbnail::automatic;
    const auto before = test::allocations;
    std::uint64_t covered = 0;
    for (unsigned i = 0; i < 4096; ++i) {
        c.fit = i % 2 == 0 ? vt::Fit::letterbox : vt::Fit::crop;
        const auto p = vt::plan(1 + i * 11, 8192 - i, c);
        CHECK(p);
        for (unsigned j = 0; j < p.tile_count(); ++j) {
            const auto tile = p.tile(j);
            CHECK(tile);
            covered += tile->source_roi.area();
        }
    }
    CHECK(covered > 0 && test::allocations == before);
    return 0;
}
