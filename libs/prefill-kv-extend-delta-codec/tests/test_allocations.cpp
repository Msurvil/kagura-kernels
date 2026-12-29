#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "support.hpp"

#include <atomic>
#include <limits>
#include <new>

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n) {
    ++test::allocations;
    if (auto* p = std::malloc(n == 0 ? 1 : n)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
    const auto n = size == 0 ? a : size;
#ifdef _WIN32
    void* p = _aligned_malloc(n, a);
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
    void* p = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }

int main() {
    std::vector<kvextend::Token> request(32768, 31);
    const kvextend::Prefix cached(request);
    const kvextend::Prefix hit(request);
    request.resize(32800, 7);
    const kvextend::Prefix longer(request);
    request[16385] = 8;
    const kvextend::Prefix forked(request);
    const kvextend::Prefix alternate(request, {7, 3});

    const auto before = test::allocations.load();
    CHECK(before > 0);
    for (int i = 0; i < 512; ++i) {
        CHECK(cached.match(hit).kind == kvextend::ReuseKind::ExactHit);
        CHECK(cached.match(longer).reused_tokens == 32768);
        CHECK(cached.match(longer.tokens()).delta_tokens.size() == 32);
        CHECK(cached.match(forked).reused_tokens == 16385);
        CHECK(cached.match(request).reused_tokens == 16385);
        CHECK(cached.match(alternate).reused_tokens == 16385);
        CHECK(cached.match(longer.tokens().first(4097)).reused_tokens == 4097);
        CHECK(cached.match(std::span<const kvextend::Token>{}).reused_tokens == 0);
    }
    CHECK(test::allocations.load() == before);
}
