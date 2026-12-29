#include "check.hpp"

#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
bool counting = false;

void* allocate(std::size_t size) {
    if (counting) ++allocations;
    if (auto* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    if (counting) ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    if (size == 0) size = 1;
#ifdef _WIN32
    void* ptr = _aligned_malloc(size, align);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (align - 1)) throw std::bad_alloc();
    void* ptr = std::aligned_alloc(align, (size + align - 1) / align * align);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc();
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace token_pack;
    constexpr std::size_t count = 1024;
    const std::vector<std::uint32_t> half_plus_one(count, 33);
    const std::vector<std::uint32_t> split_and_fill{65, 91, 23, 13, 7, 5, 1, 1, 1};
    const test::Dataset data(half_plus_one);
    const test::Dataset mixed(split_and_fill);
    Packer p;
    Tensors t;
    p.reserve(count);
    t.reserve(64);

    counting = true;
    for (int pass = 0; pass < 3; ++pass) {
        for (auto algorithm : test::algorithms) {
            Options options{64, algorithm, Oversize::split_stride, 29};
            p.pack_lengths(half_plus_one, options);
            CHECK(p.bin_count() == count);
            for (std::size_t i = 0; i < count; ++i) p.emit_bin(i, data.examples, t);
            p.pack(mixed.examples, options);
            for (std::size_t i = 0; i < p.bin_count(); ++i) p.emit_bin(i, mixed.examples, t);
            p.pack_lengths({}, options);
        }
    }
    counting = false;
    CHECK(allocations == 0);
}
