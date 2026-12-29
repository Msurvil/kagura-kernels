#include "test.hpp"
#include <dualram/workload.hpp>

#include <atomic>
#include <new>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (!bytes) bytes = 1;
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, a);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc();
    void* ptr = std::aligned_alloc(a, (bytes + a - 1) / a * a);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc();
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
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
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace dualram;
    const Model model{{8, 64, 8}, 8 * MiB, 4 * MiB};
    const auto trace = generate(model.topology, {Pattern::Drifting, 200});
    std::vector<Tier> output(trace.size());
    const Request invalid[]{{0, 1}, {8, 64}};
    for (auto policy : {Policy::LRU, Policy::SLRU}) {
        const auto prior = allocations.load();
        Router router(model, LayerConfig{4, 4, {12, 8}, policy, policy, policy});
        const auto baseline = allocations.load();
        CHECK(baseline > prior);
        for (int run = 0; run < 10; ++run) {
            CHECK(router.route_batch(trace, output) == RouteStatus::Ok);
            CHECK(router.route_batch(trace) == RouteStatus::Ok);
            CHECK(router.route_batch(invalid) == RouteStatus::InvalidRequest);
            CHECK(router.route_batch(invalid, output) == RouteStatus::OutputSizeMismatch);
        }
        CHECK(router.counters().total() == 20 * trace.size());
        for (auto count : router.counters().counts) CHECK(count > 0);
        CHECK(router.audit());
        router.reset();
        CHECK(allocations.load() == baseline);
    }
}
