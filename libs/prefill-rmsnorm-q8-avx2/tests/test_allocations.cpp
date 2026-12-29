#include "check.hpp"

#include <rmsnorm_q8/rmsnorm_q8.hpp>

#include <array>
#include <atomic>
#include <limits>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> count{0};

void aligned_free(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t size) {
    ++count;
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++count;
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) {
        size = 1;
    }
#if defined(_WIN32)
    void* p = _aligned_malloc(size, a);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
    void* p = std::aligned_alloc(a, (size + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::aligned_free(p); }

void test::allocations() {
    namespace rq = rmsnorm_q8;
    constexpr rq::Shape s{4, 512};
    std::array<float, s.rows * s.width> x, workspace;
    std::array<rq::BFloat16, s.rows * s.width> bf;
    std::array<float, s.width> gamma;
    std::array<rq::Block, s.rows * s.width / rq::block_size> output;
    gamma.fill(1);
    x.fill(-2);
    bf.fill(rq::BFloat16::from_float(-2));

    const auto start = count.load();
    for (int i = 0; i < 8; ++i) {
        CHECK(rq::fused_avx2(s, x, gamma, output) == rq::Status::ok);
        CHECK(rq::fused_avx2(s, bf, gamma, output) == rq::Status::ok);
        CHECK(rq::unfused_avx2(s, x, gamma, output, workspace) == rq::Status::ok);
        CHECK(rq::unfused_avx2(s, bf, gamma, output, workspace) == rq::Status::ok);
        CHECK(rq::reference(s, x, gamma, output) == rq::Status::ok);
        CHECK(rq::reference(s, bf, gamma, output) == rq::Status::ok);
    }
    CHECK(count.load() == start);
}
