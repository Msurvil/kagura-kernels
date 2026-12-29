#include "mixed_router/router.hpp"

#include <array>
#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

// Standalone executable so replacement operators do not affect the other tests.
namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    if (bytes == 0) {
        bytes = 1;
    }
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(bytes, alignment);
#else
        if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        ptr = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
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
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace mixed_router;
    constexpr std::size_t n = 256;
    std::array<std::uint32_t, n> ids{}, scratch{};
    std::array<float, n> weights{};
    std::array<Decision, n> output{};
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<std::uint32_t>(i % 64);
        weights[i] = static_cast<float>((i * 13) % 23) / 23;
    }
    const std::uint64_t vram[]{0xff}, hi[]{~0ULL}, lo[]{0xffffffff};
    const Residency maps{64, vram, hi, lo, hi};
    const float sensitivities[]{1.25f};

    const auto before = allocations;
    for (std::size_t rep = 0; rep < 1024; ++rep) {
        const Policy policy{0.3f, rep % 17, rep % 128, 0.5f};
        const auto result = route_layer_precision(0, {16, ids, weights}, sensitivities, maps,
                                                   policy, output, scratch);
        if (result.status != RouteStatus::ok || result.hi_ram_fetches != rep % 128) {
            return 1;
        }
    }
    return allocations == before ? 0 : 2;
}
