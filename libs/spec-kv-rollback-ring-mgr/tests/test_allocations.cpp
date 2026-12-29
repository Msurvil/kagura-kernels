#include "test_support.hpp"

#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

// This executable is single-threaded. Count all ordinary and over-aligned C++ allocations.
std::size_t calls = 0;

void* allocate(std::size_t bytes) {
    ++calls;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
    if (!bytes) bytes = 1;
#ifdef _WIN32
    if (void* p = _aligned_malloc(bytes, a)) return p;
#else
    if (bytes > (std::numeric_limits<std::size_t>::max)() - (a - 1)) throw std::bad_alloc();
    const auto rounded = (bytes + a - 1) / a * a;
    if (void* p = std::aligned_alloc(a, rounded)) return p;
#endif
    throw std::bad_alloc();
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
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

using namespace test;

int main() {
    const auto before = calls;
    Manager mgr(config(3, 7, 48));
    const auto baseline = calls;
    CHECK(baseline > before);
    for (std::size_t round = 0; round < 2048; ++round) {
        append_range(mgr, 0, round, 7);
        CHECK(mgr.fork_sequence(0, 1) == Status::ok);
        auto tx = mgr.begin_spec_verify(1, 31);
        CHECK(tx && mgr.clear(1) == Status::busy);
        CHECK(tx.append_tentative({}) == Status::invalid_token_size);
        tentative_range(tx, round + 7, 32);
        CHECK(tx.commit_accepted(round % 32) == Status::ok);
        check_range(mgr, 1, round, 8 + round % 32);
        {
            auto cancel = mgr.begin_spec_verify(0, 31);
            tentative_range(cancel, 900, round % 33);
            if (round % 2) CHECK(cancel.abort() == Status::ok);
        }
        check_range(mgr, 0, round, 7);
        CHECK(mgr.clear(0) == Status::ok);
        CHECK(mgr.clear(1) == Status::ok);
        check_pool(mgr, 0);
        CHECK(calls == baseline);
    }
}
