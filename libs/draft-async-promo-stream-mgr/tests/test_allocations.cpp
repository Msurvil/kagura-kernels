#include "test_support.hpp"
#include "draft_promo/cpu_backend.hpp"
#include "draft_promo/sim_backend.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};
}

void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (auto* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    const auto a = static_cast<std::size_t>(alignment);
    const auto n = size ? size : 1;
#ifdef _WIN32
    void* p = ::_aligned_malloc(n, a);
#else
    if (n > SIZE_MAX - (a - 1)) {
        throw std::bad_alloc();
    }
    void* p = std::aligned_alloc(a, ((n + a - 1) / a) * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

namespace {

void measure(dp::StreamEventBackend& backend) {
    dp::PromotionManager manager(backend, {2, 2, 2, 0});
    const auto before = allocations.load();
    for (unsigned i = 1; i <= 2000; ++i) {
        CHECK(manager.begin_round(i));
        const auto layer = i % 2;
        const auto copy = manager.try_promote(layer, i, test::idle());
        CHECK(copy.status == dp::Status::Submitted);
        CHECK(manager.try_promote(layer, i, test::idle()).status == dp::Status::AlreadyPresent);
        CHECK(backend.wait(copy.fence));
        manager.poll();
        CHECK(manager.inspect(layer, copy.slot)->state == dp::SlotState::Ready);
        const auto read = manager.try_read(layer, i, test::idle());
        CHECK(read.status == dp::Status::Submitted);
        const auto status = manager.evict(layer, i);
        CHECK(status == dp::Status::Evicted || status == dp::Status::EvictPending);
        CHECK(backend.wait(read.fence));
        manager.flush_and_drain();
    }
    CHECK(allocations.load() == before);
}

} // namespace

int main() {
    dp::SimBackend sim;
    ::measure(sim);
    dp::CpuBackend cpu;
    ::measure(cpu);
}
