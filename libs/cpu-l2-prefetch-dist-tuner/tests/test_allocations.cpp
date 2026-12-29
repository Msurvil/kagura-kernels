#include "check.hpp"
#include "l2prefetch/tuner.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace tests {

std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    bytes = bytes == 0 ? 1 : bytes;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(bytes);
    } else {
#ifdef _WIN32
        p = ::_aligned_malloc(bytes, alignment);
#else
        if (::posix_memalign(&p, alignment, bytes) != 0) {
            throw std::bad_alloc();
        }
#endif
    }
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace tests

void* operator new(std::size_t n) { return tests::allocate(n); }
void* operator new[](std::size_t n) { return tests::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return tests::allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return tests::allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { tests::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { tests::release_aligned(p); }

int main() {
    namespace lp = l2prefetch;
    using Tuner = lp::StridePrefetchTuner;
    std::array<std::byte, 144 * 67> bytes{};
    tests::fill(bytes);
    const auto before = tests::allocations;
    Tuner automatic;
    Tuner external;
    for (auto stride : lp::block_strides) {
        auto data = std::span(bytes).first(stride * 67);
        const auto expected = tests::reference(data);
        tests::every_setting([&](lp::Setting setting) {
            CHECK(lp::stream(data, stride, setting) == expected);
        });
        for (std::size_t i = 0; i < Tuner::warmup_calls + Tuner::probe_period * 2; ++i) {
            CHECK(automatic.run(data, stride) == expected);
            const auto plan = external.plan(stride);
            external.complete(stride, plan.measure ? 1.0 : 0.0);
        }
        CHECK(automatic.ready(stride));
        CHECK(external.best(stride) == lp::Setting{});
    }
    CHECK(tests::allocations == before);
}
