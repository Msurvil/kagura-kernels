#include "support.hpp"

#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++test::allocations;
    if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t n, std::align_val_t a) {
    ++test::allocations;
    const auto align = static_cast<std::size_t>(a);
    if (!n) n = 1;
#ifdef _MSC_VER
    void* p = _aligned_malloc(n, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, n) != 0) p = nullptr;
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void aligned_release(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }

int main() {
    for (auto b : test::widths) {
        const auto l = test::layout({19, 29, b, 8, 5});
        test::Bytes raw(l.raw_bytes), packed(l.packed_bytes), out(l.raw_bytes);
        test::fill_bytes(raw);
        const auto before = test::allocations;
        for (auto backend : {wpk::Backend::automatic, wpk::Backend::portable}) {
            for (int i = 0; i < 5; ++i) {
                wpk::Layout read{};
                CHECK(wpk::pack(l.shape, raw, packed, backend) == wpk::Status::ok);
                CHECK(wpk::inspect(packed, read, backend) == wpk::Status::ok);
                CHECK(wpk::unpack(packed, out, backend) == wpk::Status::ok);
                CHECK(out == raw);
            }
        }
        CHECK(before == test::allocations);
    }
}
