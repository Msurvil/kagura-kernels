#include "fixture.hpp"

#include <atomic>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};

void* allocate(std::size_t bytes) {
    ++calls;
    if (auto* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    auto* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    auto* p = std::aligned_alloc(a, bytes ? ((bytes + a - 1) / a) * a : a);
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    test::Inputs in(mxqkv::max_m);
    test::Outputs out(mxqkv::max_m);
    in.randomize();
    test::require(calls.load() > 0, "allocation counter failed to observe fixture setup");
    const auto before = calls.load();
    for (int m : {1, 4, 5, 8}) {
        test::require(mxqkv::reference(in.problem(m, out)), "reference");
    }
    test::require(calls.load() == before, "allocation in CPU hot path");
}
