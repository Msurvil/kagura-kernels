#include "test.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate_bytes(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    auto* p = _aligned_malloc(size ? size : 1, a);
#else
    if (size > std::numeric_limits<std::size_t>::max() - a) throw std::bad_alloc();
    auto* p = std::aligned_alloc(a, size ? ((size + a - 1) / a) * a : a);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    constexpr std::size_t width = 513, rows = 33;
    std::vector<float> x(width * rows);
    std::vector<std::uint16_t> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = (i % 2 == 0) ? 0x1p40f : 1.0f;
        y[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x[i]) >> 16);
    }
    CHECK(allocations >= 2);
    const std::string name(100, 'w');
    for (auto backend : test::backends()) {
        for (unsigned flags = 0; flags < 8; ++flags) {
            imatrix::Collector stats;
            auto& t = stats.add_tensor(name, width, {
                flags & 1 ? imatrix::Summation::exact : imatrix::Summation::fp64,
                bool(flags & 2), bool(flags & 4)});
            const auto before = allocations;
            for (unsigned i = 0; i < 8; ++i) {
                stats.at(name).add(x, backend);
                t.add_bf16(y, backend);
            }
            CHECK(t.n_tokens() == 16 * rows);
            CHECK(t.importance(width - 1) > 0);
            CHECK(allocations == before);
        }
    }
}
