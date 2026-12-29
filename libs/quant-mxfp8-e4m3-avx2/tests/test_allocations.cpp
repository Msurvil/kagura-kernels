#include "test_support.hpp"

#include <atomic>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    n = n ? n : 1;
    void* p;
    if (alignment == 0) {
        p = std::malloc(n);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            throw std::bad_alloc();
        }
        p = std::aligned_alloc(alignment, (n + alignment - 1) & ~(alignment - 1));
#endif
    }
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    std::array<float, 32 * 16> input{}, output{};
    std::array<mxfp8::Block, 16> blocks{};
    input.fill(1.0f);
    const auto initial = calls.load();
    for (int i = 0; i < 64; ++i) {
        input[i] = -input[i];
        CHECK(mxfp8::scalar::encode(input, blocks));
        CHECK(mxfp8::scalar::decode(blocks, output));
        CHECK(mxfp8::scalar::dot(blocks, input) == 512);
        CHECK(mxfp8::scalar::dot(blocks, blocks) == 512);
        CHECK(mxfp8::avx2::encode(input, blocks));
        CHECK(mxfp8::avx2::decode(blocks, output));
        CHECK(mxfp8::avx2::dot(blocks, input) == 512);
        CHECK(mxfp8::avx2::dot(blocks, blocks) == 512);
        const auto first = std::span(input).first<32>();
        const auto scale = static_cast<std::uint8_t>(i);
        CHECK(mxfp8::avx2::encode_block(first, scale) == mxfp8::scalar::encode_block(first, scale));
        CHECK(input == output);
    }
    CHECK(calls.load() == initial);
}
