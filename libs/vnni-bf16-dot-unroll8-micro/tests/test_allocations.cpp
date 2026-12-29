#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++test::allocations;
    bytes = bytes == 0 ? 1 : bytes;
    void* block;
    if (alignment == 0) {
        block = std::malloc(bytes);
    } else {
#ifdef _WIN32
        block = _aligned_malloc(bytes, alignment);
#else
        const std::size_t padded = (bytes + alignment - 1) & ~(alignment - 1);
        block = padded >= bytes ? std::aligned_alloc(alignment, padded) : nullptr;
#endif
    }
    if (!block) {
        throw std::bad_alloc{};
    }
    return block;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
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

namespace test {

template<class T>
void exercise() {
    constexpr vnni::shape d{7, 259, 8};
    std::array<vnni::bf16, d.rows * d.k> w;
    std::array<T, d.tokens * d.k> x;
    std::array<float, d.rows * d.tokens> y{};
    std::array<double, d.rows * d.tokens> ref{};
    w.fill(vnni::bf16::from_float(0.5f));
    x.fill(test::encode<T>(2.0f));
    for (int trial = 0; trial < 4; ++trial) {
        test::check(vnni::gemv_reference(d, w, x, ref));
        test::check(vnni::dot_reference(w.data(), x.data(), d.k) == ref[0]);
        for (auto mode : test::kernels) {
            test::check(vnni::gemv(d, w, x, y, mode));
            test::check(y.back() == ref.back());
            test::check(vnni::dot(w.data(), x.data(), d.k, mode) == ref[0]);
        }
        x[0] = test::encode<T>(-516.0f);
    }
}

} // namespace test

int main() {
    const auto before = test::allocations.load();
    test::exercise<float>();
    test::exercise<vnni::bf16>();
    test::check(test::allocations.load() == before);
}
