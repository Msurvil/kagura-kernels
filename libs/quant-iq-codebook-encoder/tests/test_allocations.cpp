#include "support.hpp"

#include <atomic>
#include <limits>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++test::allocations;
    bytes = bytes == 0 ? 1 : bytes;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(bytes);
    } else {
#if defined(_WIN32)
        p = _aligned_malloc(bytes, alignment);
#else
        if (bytes <= std::numeric_limits<std::size_t>::max() - alignment) {
            p = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_WIN32)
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

int main() {
    test::random_stream stream;
    const auto x = stream.signal();
    test::samples w{}, y{};
    for (unsigned i = 0; i < w.size(); ++i) {
        w[i] = float(i % 5);
    }
    iq::block15 a;
    iq::block20 b;
    const auto before = test::allocations.load();
    for (unsigned i = 0; i < 128; ++i) {
        const iq::options config{3, i % 2 ? iq::backend::automatic : iq::backend::scalar};
        CHECK(iq::encode(x, a, w, config));
        CHECK(iq::decode(a, y));
        CHECK(iq::evaluate(x, y, w)->cosine > 0);
        CHECK(iq::encode(x, b, {}, config));
        CHECK(iq::decode(b, y));
        CHECK(iq::evaluate(x, y)->cosine > 0);
    }
    CHECK(test::allocations.load() == before);
}
