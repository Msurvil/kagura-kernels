#include "support.hpp"

#include <array>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) size = 1;
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(size, a)) return p;
#else
    if (size > (std::numeric_limits<std::size_t>::max)() - (a - 1)) throw std::bad_alloc();
    if (void* p = std::aligned_alloc(a, (size + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    const std::string long_name(1024, '\t');
    const ge::Node nodes[] = {{long_name, "Op", 123456789, 123, 4096, 42}};
    const ge::Edge edges[] = {{0, 0}};
    const ge::GraphView graph{"test", nodes, edges};
    std::array<char, 8192> storage{};
    const auto before = allocations;
    for (auto format : test::formats) {
        for (int pass = 0; pass < 100; ++pass) {
            const auto size = ge::measure(graph, format);
            const auto full = ge::serialize(graph, format, storage);
            const auto part = ge::serialize(graph, format, std::span<char>(storage).first(8));
            test::require(size && full && full.bytes == size.bytes);
            test::require(part.error == ge::Error::insufficient_space && part.bytes == size.bytes);
        }
    }
    test::require(before == allocations);
    return 0;
}
