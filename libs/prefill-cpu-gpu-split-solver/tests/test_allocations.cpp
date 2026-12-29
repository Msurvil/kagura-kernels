#include "checks.hpp"

#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    bytes = bytes == 0 ? 1 : bytes;
#ifdef _WIN32
    void* const p = _aligned_malloc(bytes, a);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
    void* const p = std::aligned_alloc(a, (bytes + a - 1) / a * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return ::test::allocate(n); }
void* operator new[](std::size_t n) { return ::test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::test::aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::test::release_aligned(p); }

int main() {
    std::array<ps::Expert, 64> active{};
    for (std::uint32_t i = 0; i < active.size(); ++i) {
        active[i] = {63 - i, 1 + 30 * (i % 8), 65536};
    }
    const auto initial = ::test::allocations;
    ps::Workspace workspace(8192);
    const auto before = ::test::allocations;
    CHECK(before > initial);
    for (int repeat = 0; repeat < 32; ++repeat) {
        const ps::Layer layer(active);
        const auto threshold = layer.threshold(32);
        const auto greedy = layer.greedy();
        const auto optimal = layer.optimal(workspace);
        const auto replay = layer.evaluate(optimal.cpu_set());
        CHECK(threshold.status == ps::Status::ok && greedy.status == ps::Status::ok);
        CHECK(optimal.status == ps::Status::ok && replay.status == ps::Status::ok);
        CHECK(replay.timing.makespan_ticks <= greedy.timing.makespan_ticks);
    }
    CHECK(::test::allocations == before);
}
