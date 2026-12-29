#include "test.hpp"

#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {

// This executable is single-threaded. Only count calls inside the audit window.
bool auditing = false;
std::size_t allocations = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (auditing) ++allocations;
    if (n == 0) n = 1;
    void* p;
    if (alignment == 0) {
        p = std::malloc(n);
    } else {
#if defined(_MSC_VER)
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw std::bad_alloc();
        const auto rounded = (n + alignment - 1) & ~(alignment - 1);
        p = std::aligned_alloc(alignment, rounded);
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace vnni;
    constexpr Shape shape{8, 8};
    std::vector<float> floats(64 * hidden_size, 1.0f);
    std::vector<std::uint16_t> words(floats.size());
    std::vector<float> out(8 * hidden_size);
    std::vector<float> weights(64, 0.125f);

    auditing = true;
    ::operator delete(::operator new(8));
    constexpr auto alignment = std::align_val_t{64};
    ::operator delete[](::operator new[](8, alignment), alignment);
    CHECK(allocations == 2);
    allocations = 0;
    for (auto backend : test::backends) {
        if (!available(backend)) continue;
        for (int i = 0; i < 3; ++i) {
            CHECK(f32_to_bf16(floats, words, backend) == Status::ok);
            CHECK(accumulate_bf16(shape, words, weights, out, backend) == Status::ok);
            CHECK(bf16_to_f32(words, floats, backend) == Status::ok);
            CHECK(f32_to_fp16(floats, words, backend) == Status::ok);
            CHECK(accumulate_fp16(shape, words, weights, out, backend) == Status::ok);
            CHECK(fp16_to_f32(words, floats, backend) == Status::ok);
            CHECK(accumulate_f32(shape, floats, weights, out, backend) == Status::ok);
        }
    }
    auditing = false;
    CHECK(allocations == 0);
    CHECK(out.back() >= 9.0f);
}
