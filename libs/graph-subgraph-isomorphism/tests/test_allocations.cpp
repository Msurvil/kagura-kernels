#include "check.hpp"

#include <cstdlib>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* counted(void* memory) {
    if (!memory) {
        throw std::bad_alloc{};
    }
    ++allocations;
    return memory;
}
} // namespace

void* operator new(std::size_t n) { return ::counted(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#if defined(_WIN32)
    return ::counted(::_aligned_malloc(n, a));
#else
    if (n > SIZE_MAX - (a - 1)) {
        throw std::bad_alloc{};
    }
    return ::counted(std::aligned_alloc(a, (n + a - 1) / a * a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    constexpr gsi::Node x{1, 32}, y{2, 32};
    const gsi::Graph host({x, y, y, x, x, y}, {{0, 1}, {0, 2}, {1, 3}, {2, 3}, {4, 5}});
    const gsi::Graph path({x, {gsi::any_type, 32}, x}, {{0, 1}, {1, 2}});
    const gsi::Graph edge({x, y}, {{0, 1}});
    const gsi::Graph absent({{3, 32}});
    gsi::Matcher matcher(host.size(), path.size());
    CHECK(allocations > 0);
    const auto before = allocations;
    std::size_t sum = 0;
    for (int i = 0; i < 100; ++i) {
        CHECK(matcher.count(host, path, {.induced = true}) == 2);
        CHECK(matcher.count(host, edge, {.closed_intermediates = true}) == 1);
        CHECK(matcher.count(host, path, {.anchor = gsi::Anchor{1, 2}}) == 1);
        CHECK(matcher.count(host, absent) == 0);
        CHECK(matcher.for_each(host, path, [&](gsi::Mapping ids) {
            sum += ids[2];
            return false;
        }) == 1);
    }
    CHECK(allocations == before);
    CHECK(sum == 300);
    return 0;
}
