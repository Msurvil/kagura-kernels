#include "support.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

using namespace test;

namespace {
thread_local bool trainer = false;
thread_local bool measure = false;
thread_local unsigned calls = 0;
std::atomic<bool> hold_writer{false};

void allocation() noexcept {
    if (measure) ++calls;
    // Hold the writer at path construction so neither slot can be recycled.
    if (!trainer)
        while (hold_writer.load()) std::this_thread::yield();
}
} // namespace

void* operator new(std::size_t size) {
    allocation();
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    allocation();
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) size = 1;
#ifdef _WIN32
    if (auto* p = _aligned_malloc(size, a)) return p;
#else
    if (size <= SIZE_MAX - a + 1)
        if (auto* p = std::aligned_alloc(a, ((size + a - 1) / a) * a)) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    trainer = true;
    TempDir dir;
    constexpr unsigned count = 64;
    std::array<std::string, count> names;
    std::array<TensorView, count> tensors;
    const std::uint64_t value = 1234;
    for (unsigned i = 0; i < count; ++i) {
        names[i] = std::string(90, 'w') + std::to_string(count - i);
        tensors[i] = {names[i], DType::u64, {}, std::as_bytes(std::span(&value, 1))};
    }
    AsyncCheckpointSaver saver({dir.path, count * 8, count, 2});
    hold_writer = true;
    measure = true;
    const auto bad = saver.submit_snapshot(0, {});
    const auto first = saver.submit_snapshot(1, tensors);
    const auto second = saver.submit_snapshot(2, tensors);
    const auto full = saver.submit_snapshot(3, tensors);
    measure = false;
    hold_writer = false;
    CHECK(bad == SubmitResult::invalid && first == SubmitResult::accepted);
    CHECK(second == SubmitResult::accepted && full == SubmitResult::busy);
    saver.flush();
    CHECK(CheckpointLoader::load_latest(dir.path).metadata.step == 2);

    for (unsigned i = 0; i < 32; ++i) {
        measure = true;
        const auto status = saver.submit_snapshot(4 + i, tensors);
        measure = false;
        CHECK(status == SubmitResult::accepted);
        saver.flush();
    }
    CHECK(calls == 0);
}
