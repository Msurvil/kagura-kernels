#include "support.hpp"

#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

// This executable is single-threaded. Count all calls, including allocations
// released again before the workspace operation returns.
std::size_t allocations = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    n = std::max(n, std::size_t{1});
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(n);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(n, alignment);
#else
        if (n <= std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            ptr = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }

int main() {
    using namespace test;
    for (auto backend : backends) {
        constexpr size_t m = 197, n = 17, k = 199;
        const auto before_setup = allocations;
        muon::Workspace work(m, n, backend);
        check(allocations > before_setup, "allocation counter not active");
        const auto scratch = work.scratch_bytes();
        const auto a = random_buffer(m * k, 123);
        const auto b = random_buffer(k * n, 321);
        const auto gradient = random_buffer(m * n, 891);
        Buffer velocity(m * n), weights(m * n), output(m * n), gram(n * n);
        const auto before = allocations;
        for (int i = 0; i < 4; ++i) {
            work.gemm(a, b, output, k);
            work.gram(gradient, gram);
            work.orthogonalize(gradient, output);
            work.step(weights, gradient, velocity);
        }
        check(allocations == before, "heap allocation in workspace operations");
        check(work.scratch_bytes() == scratch, "arena size changed");
        check(norm(weights) > 0 && norm(output) > 0 && norm(gram) > 0, "empty result");
    }
}
