#include "files.hpp"

#include <array>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate_memory(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#ifdef _WIN32
    void* p = _aligned_malloc(n, a);
#else
    if (n > std::numeric_limits<std::size_t>::max() - a + 1) {
        throw std::bad_alloc();
    }
    void* p = std::aligned_alloc(a, ((n + a - 1) / a) * a);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return ::allocate_memory(n); }
void* operator new[](std::size_t n) { return ::allocate_memory(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    const test::Directory dir("allocations");
    const trs::CheckpointManager manager(dir.root / "train");
    trs::TrainingState state;
    std::array<float, 257> gradient{};
    const auto before = allocations;
    for (auto kind : {trs::Schedule::Cosine, trs::Schedule::Linear, trs::Schedule::WSD,
                      trs::Schedule::InverseSqrt, trs::Schedule::ConstantWithWarmup}) {
        const trs::ScheduleConfig config{kind, 50, 1000, 0.003, 0.0001, 0.5, trs::Tail::Exponential};
        trs::LearningRate lr(config);
        trs::GradClipTracker tracker;
        for (unsigned step = 0; step < 1024; ++step) {
            gradient.fill(0.25f);
            const auto kernel = step % 2 ? trs::Kernel::Auto : trs::Kernel::Scalar;
            CHECK(tracker.clip(gradient, kernel).coefficient < 1);
            CHECK(tracker.clip_rate() == 1);
            CHECK(lr.next() == trs::lr_at(config, step));
        }
        state.lr_state = lr.state();
        state.grad_stats = tracker.state();
        state.step = lr.state().step;
        manager.save(state);
        const auto restored = manager.load();
        CHECK(restored && restored->state == state);
        CHECK(trs::GradClipTracker::restore(restored->state.grad_stats).clip_rate() == 1);
        CHECK(trs::LearningRate::restore(restored->state.lr_state).current() == lr.current());
    }
    CHECK(allocations == before);
}
