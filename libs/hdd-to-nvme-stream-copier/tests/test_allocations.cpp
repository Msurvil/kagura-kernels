#include "memory.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<bool> measuring{false};
std::atomic<std::size_t> allocations{0};

void count_allocation() {
    if (measuring.load(std::memory_order_relaxed)) ++allocations;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) {
    count_allocation();
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    count_allocation();
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto p = _aligned_malloc(n, a)) return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, n) == 0) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

using namespace test;

struct Measured : Memory {
    using Memory::Memory;
    bool checkpoint(std::uint64_t offset, const Digest& digest) override {
        // All threads have started. Count across the steady-state transfers.
        measuring = offset != source.size();
        return Memory::checkpoint(offset, digest);
    }
};

int main() {
    detail::Pool pool(settings());
    Measured io(4 * 1024 * 1024);
    const auto result = detail::pump(io, pool, io.source.size(), 65536, {});
    CHECK(io.commits == 64 && result.digest == hash(io.source));
    CHECK(allocations.load() == 0);
}
