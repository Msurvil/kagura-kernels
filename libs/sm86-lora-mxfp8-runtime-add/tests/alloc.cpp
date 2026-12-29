#include "sm86_lora/runtime.hpp"
#include "../support/data.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    if (!bytes) bytes = 1;
    void* memory;
    if (!alignment) memory = std::malloc(bytes);
#ifdef _WIN32
    else memory = _aligned_malloc(bytes, alignment);
#else
    else memory = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    if (!memory) throw std::bad_alloc{};
    return memory;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

// Replace ordinary, array and over-aligned C++ allocation in this executable.
void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

#ifdef AUDIT_MALLOC
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __wrap_malloc(std::size_t bytes) {
    ++allocations;
    return __real_malloc(bytes);
}
void* __wrap_calloc(std::size_t count, std::size_t size) {
    ++allocations;
    return __real_calloc(count, size);
}
void* __wrap_realloc(void* memory, std::size_t bytes) {
    ++allocations;
    return __real_realloc(memory, bytes);
}
}
#endif

int main() {
    sample::Problem data;
    const auto before = allocations;
    if (!before) return 1; // Fixture allocation verifies that interception works.
    for (int m : {1, sm86_lora::max_batch}) {
        if (!reference(data.layer(m))) return 1;
        for (int r : sample::ranks)
            if (!reference(data.layer(m), data.adapter(r))) return 1;
        if (!reference(data.layer(m), {})) return 1;
    }
    const auto count = allocations - before;
    std::printf("Hot path allocations: %zu\n", count);
    return count == 0 ? 0 : 1;
}
