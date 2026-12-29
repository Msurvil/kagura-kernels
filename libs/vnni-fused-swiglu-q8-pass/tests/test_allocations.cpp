#include "check.hpp"

#include <array>
#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> allocations{};
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n == 0 ? 1 : n)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t n, std::align_val_t a) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(a);
    const auto bytes = n == 0 ? alignment : n;
#ifdef _MSC_VER
    auto* p = _aligned_malloc(bytes, alignment);
#else
    auto* p = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    namespace sq = swiglu_q8;
    constexpr std::size_t count = 8 * 8192;
    static std::array<float, count> gate, up, scratch;
    static std::array<sq::Block, count / 32> out;
    gate.fill(-2.5f);
    up.fill(0.25f);
    const sq::Batch batch{8, 8192, gate, up};
    const auto before = allocations.load();
    for (auto mode : test::modes) {
        for (int i = 0; i < 4; ++i) {
            test::require(sq::fused(batch, out, mode));
            test::require(sq::unfused(batch, out, scratch, mode));
            test::require(sq::reference(batch, out, mode));
            test::require(out.back().qs[31] == -127);
        }
    }
    test::require(allocations.load() == before);
}
