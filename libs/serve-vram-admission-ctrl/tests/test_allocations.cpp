#include "check.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

constinit std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    size = size == 0 ? 1 : size;
    void* result = nullptr;
    if (!alignment) {
        result = std::malloc(size);
    } else {
#ifdef _WIN32
        result = _aligned_malloc(size, alignment);
#else
        if (size > SIZE_MAX - (alignment - 1)) {
            throw std::bad_alloc();
        }
        const auto rounded = ((size + alignment - 1) / alignment) * alignment;
        result = std::aligned_alloc(alignment, rounded);
#endif
    }
    if (!result) {
        throw std::bad_alloc();
    }
    return result;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

using namespace admission;

int main() {
    auto c = test::config();
    c.max_concurrency = 2;
    c.max_queue_depth = 1;
    c.burst_tokens = 3;
    Controller ctrl(c);
    const auto initial = test::allocations.load();
    CHECK(initial > 0);
    for (Millis round = 0; round < 10000; ++round) {
        const auto t = round * 10;
        const Request fast{Priority::Interactive, 60, 10};
        const auto batch = ctrl.try_admit({Priority::Batch, 20, 10}, t);
        const auto decode = ctrl.try_admit(fast, t);
        const auto wait = ctrl.try_admit({Priority::Background, 40}, t);
        CHECK(wait.outcome == Outcome::Queued);
        CHECK(ctrl.try_admit(fast, t).outcome == Outcome::RejectedRetryAfter);
        CHECK(ctrl.grow(decode.ticket, 10, t));
        CHECK(ctrl.inspect(batch.ticket).state == State::Paused);
        CHECK(ctrl.shrink(decode.ticket, 21, t));
        CHECK(ctrl.snapshot().resumptions == round + 1);
        CHECK(ctrl.release(decode.ticket, t));
        ctrl.tick(t);
        CHECK(ctrl.inspect(wait.ticket).state == State::Active);
        CHECK(ctrl.release(wait.ticket, t));
        CHECK(ctrl.release(batch.ticket, t));
    }
    CHECK(test::allocations.load() == initial);
    return 0;
}
