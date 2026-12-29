#include "check.hpp"

#include <atomic>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> calls{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (!size) size = 1;
    void* p;
    if (!alignment) {
        p = std::malloc(size);
    } else {
#ifdef _WIN32
        p = _aligned_malloc(size, alignment);
#else
        if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1))
            throw std::bad_alloc{};
        p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    }
    if (!p) throw std::bad_alloc{};
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

namespace test {

template<std::size_t N>
void exercise() {
    using namespace xmm_lut;
    PackedBlock<N> w[6]{};
    Q8 x[16]{};
    Result y[24]{};
    for (auto& a : x) a.values.fill(253);
    for (auto& a : w) a.bytes.fill(91);
    for (const auto path : {Backend::gpr, Backend::direct_xmm, Backend::scalar}) {
        for (std::size_t m = 1; m <= 8; ++m) {
            for (int rep = 0; rep < 3; ++rep) {
                CHECK(xmm_lut::gemv<N>({3, 2, m}, w, {x, 2 * m}, {y, 3 * m}, {path})
                      == Status::ok);
            }
        }
    }
}

} // namespace test

int main() {
    const auto start = test::calls.load();
    test::exercise<256>();
    test::exercise<2048>();
    CHECK(test::calls.load() == start);
}
