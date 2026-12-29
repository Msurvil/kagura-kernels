#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>
#include <nvme/simulated_priority_scheduler.hpp>

#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

static std::atomic<std::size_t> allocations{0};

void* operator new(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto boundary = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(bytes ? bytes : 1, boundary)) {
#else
    void* p = nullptr;
    if (::posix_memalign(&p, boundary, bytes ? bytes : 1) == 0) {
#endif
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace nvme;
    ThrottlerConfig config;
    config.foreground = {100'000'000, 4096};
    IoPriorityThrottler io(config);
    SimulatedPriorityScheduler<IoPriorityThrottler::Permit, 4> scheduler;
    const auto before = allocations.load();
    for (std::uint64_t i = 0; i < 50'000; ++i) {
        const auto now = i * 1000;
        auto read = io.try_acquire(Priority::foreground, 4096, now);
        CHECK(read && scheduler.try_push(Priority::foreground, std::move(read)));
        auto prefetch = io.try_acquire_background_up_to(65536, now);
        CHECK(prefetch && scheduler.try_push(Priority::background, std::move(prefetch)));
        const auto done = now + (i % 500 < 100 ? 900 : 100);
        scheduler.pop()->complete(done);
        scheduler.pop()->complete(done);
        io.pause_background();
        CHECK(!io.try_acquire(Priority::background, 1, done));
        io.resume_background();
        CHECK(io.stats().bg_qd == 0);
    }
    CHECK(io.stats().completed_windows == 500);
    CHECK(allocations.load() == before);
}
