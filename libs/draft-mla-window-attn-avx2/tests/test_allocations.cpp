#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "test_support.hpp"

#include <new>

namespace tests {
std::size_t allocations = 0;

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace tests

void* operator new(std::size_t bytes) {
    ++tests::allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) {
    return ::operator new(bytes);
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++tests::allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(bytes ? bytes : 1, a)) {
        return p;
    }
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, bytes ? bytes : 1) == 0) {
        return p;
    }
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    return ::operator new(bytes, alignment);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { tests::release_aligned(p); }

namespace tests {

template<class T>
void no_allocations() {
    Example<T> ex({384, 389, 387, 4, 9, 3, 129});
    auto work = ex.scratch();
    auto kv = ex.cache();
    auto before = tests::allocations;
    for (auto mode : {dm::ExpMode::polynomial, dm::ExpMode::standard}) {
        for (auto mask : {dm::Mask::causal, dm::Mask::bidirectional_block}) {
            ex.c.mask = mask;
            for (int i = 0; i < 5; ++i) {
                const auto status = dm::attention_forward(ex.c, ex.q, kv, ex.out, work, mode);
                tests::check(status == dm::Status::ok, "forward failed");
            }
        }
    }
    tests::check(tests::allocations == before, "operator new called in forward");
}

} // namespace tests

int main() {
    tests::no_allocations<float>();
    tests::no_allocations<dm::BFloat16>();
    tests::no_allocations<dm::Float16>();
    tests::check(tests::allocations > 0, "allocation counter inactive");
}
