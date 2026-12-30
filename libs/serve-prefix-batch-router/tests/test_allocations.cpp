#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};

void* allocate_bytes(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (!size) size = 1;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(size, a);
#else
    void* ptr = std::aligned_alloc(a, ((size - 1) / a + 1) * a);
#endif
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t size) { return allocate_bytes(size); }
void* operator new[](std::size_t size) { return allocate_bytes(size); }
void* operator new(std::size_t size, std::align_val_t a) { return allocate_aligned(size, a); }
void* operator new[](std::size_t size, std::align_val_t a) { return allocate_aligned(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

namespace pr = prefix_router;

int main() {
    for (const auto policy : {pr::Policy::FCFS, pr::Policy::LPM, pr::Policy::PrefixAwareFair}) {
        const auto initial = allocations.load();
        pr::PrefixBatchRouter router({policy, 16, 6, 7, 100, 2, 4});
        const auto baseline = allocations.load();
        CHECK(baseline > initial);
        for (pr::Token cycle = 0; cycle < 100; ++cycle) {
            for (pr::Token id = 0; id < 16; ++id) {
                std::array<pr::Token, 6> tokens{cycle, id % 4, cycle, id, id, 0};
                CHECK(router.enqueue({id, tokens}, cycle) == pr::Status::ok);
                pr::Score score{};
                CHECK(router.score(id, cycle, score));
                CHECK(router.cached_prefix(tokens) == 0);
            }
            CHECK(router.enqueue({20, {}}, cycle) == pr::Status::full);
            std::array<pr::Dispatch, 4> batch{};
            while (router.waiting()) {
                CHECK(router.dispatch(cycle, batch).count == batch.size());
                for (const auto& item : batch) test::done(router, item.id);
            }
        }
        CHECK(router.statistics().completed == 1600);
        CHECK(allocations.load() == baseline);
    }
    return 0;
}
