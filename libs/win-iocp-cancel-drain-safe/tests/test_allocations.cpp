#include "file_fixture.hpp"
#include "safe_io/file_backend.hpp"

#include <new>
#include <thread>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    void* p = nullptr;
#ifdef _WIN32
    p = _aligned_malloc(size ? size : 1, align);
#else
    if (::posix_memalign(&p, align, size ? size : 1) != 0) {
        throw std::bad_alloc();
    }
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t size) { return ::allocate(size); }
void* operator new[](std::size_t size) { return ::allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    using namespace safe_io;
    auto owned = std::make_unique<MockBackend>();
    auto& mock = *owned;
    SafeIoSlotTable table(16, 32, std::move(owned));
    const auto before = allocations.load();
    CHECK(before > 0);
    for (unsigned gen = 0; gen < 1000; ++gen) {
        for (unsigned i = 0; i < 16; ++i) {
            CHECK(table.try_submit(gen, i, 32) == SubmitResult::accepted);
        }
        CHECK(table.try_submit(gen, 0, 1) == SubmitResult::full);
        CHECK(table.cancel_generation(gen) == 16);
        for (unsigned i = 0; i < 16; ++i) {
            CHECK(mock.complete_one(i, i % 2 ? MockResult::force_success : MockResult::honor_cancel));
        }
    }
    table.drain_all_before_destroy();
    CHECK(allocations.load() == before);
    test_support::expect_clean(table, 16'000);

    test_support::TempFile file;
    SafeIoSlotTable reads(16, 32, make_file_backend(file.path));
    const auto before_file = allocations.load();
    for (unsigned gen = 0; gen < 256; ++gen) {
        for (unsigned i = 0; i < 16; ++i) {
            CHECK(reads.try_submit(gen, i * 32, 32) == SubmitResult::accepted);
        }
        reads.cancel_generation(gen);
        while (reads.inflight() != 0) {
            std::this_thread::yield();
        }
    }
    CHECK(allocations.load() == before_file);
    reads.drain_all_before_destroy();
    test_support::expect_clean(reads, 4096);
    CHECK(reads.statistics().failed == 0);
}
