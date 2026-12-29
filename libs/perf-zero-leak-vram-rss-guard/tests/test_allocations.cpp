#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations{};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    void* p{};
#ifdef _WIN32
    p = _aligned_malloc(bytes == 0 ? 1 : bytes, align);
#else
    if (::posix_memalign(&p, align, bytes == 0 ? 1 : bytes) != 0) {
        throw std::bad_alloc{};
    }
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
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
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace leak_guard;
    const Counter zero{[](void*) -> std::optional<std::uint64_t> { return 0; }};
    ResourceSampler native(zero, zero);
    CHECK(native.sample());
    std::array<ResourceSample, 129> trace{};
    for (auto& sample : trace) {
        sample = {30, 40, 3, 4, 0};
    }
    MockSampler mock(trace);
    const auto before = allocations;
    auto cycle = [state = std::array<int, 128>{}]() mutable { return ++state[0] > 0; };
    const auto result = LeakRegressionGuard({4, 128, true, true}).run(mock, cycle);
    CHECK(result.exit_code() == 0 && result.samples == trace.size());
    for (int i = 0; i < 32; ++i) {
        CHECK(native.sample());
    }
    CHECK(allocations == before);
}
