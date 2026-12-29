#include "check.hpp"
#include "wddm/guard.hpp"

#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::size_t allocations{};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    ++allocations;
    size = size ? size : 1;
    void* result{};
    if (!alignment) {
        result = std::malloc(size);
    } else {
#ifdef _WIN32
        result = _aligned_malloc(size, alignment);
#else
        if (size > (std::numeric_limits<std::size_t>::max)() - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        result = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    }
    if (!result) {
        throw std::bad_alloc{};
    }
    return result;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return ::test::allocate(n); }
void* operator new[](std::size_t n) { return ::test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::test::free_aligned(p); }

int main() {
    using namespace wddm;
    const auto probe = ::test::allocations;
    ::operator delete(::operator new(7));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(::test::allocations == probe + 2);

    constexpr GuardConfig config{.cooldown_epochs = 1};
    constexpr Residency current{12, 64, true};
    constexpr ReplayFrame quiet{4096 * MiB, 512 * MiB, 200 * MiB};
    constexpr ReplayFrame frames[]{quiet, {4096 * MiB, 1100 * MiB, 1200 * MiB},
                                   {4096 * MiB, 2100 * MiB, 1200 * MiB}, quiet, quiet};
    WddmPressureGuard guard(config);
    ReplayBudgetSource source(frames);
    const auto start = ::test::allocations;
    unsigned states = 0;
    for (int i = 0; i < 20000; ++i) {
        source.rewind();
        source.set_workload_bytes(config.resident_bytes(current));
        VramBudget sample{};
        while (source.query(sample)) {
            const auto d = guard.step(sample, current, {18, 128, true}, 16 * MiB);
            states |= 1u << static_cast<unsigned>(d.state);
            CHECK(d.actions.project(current).dyn_slots >= config.min_dyn_slots);
        }
    }
    CHECK(states == 15);
    CHECK(::test::allocations == start);
}
