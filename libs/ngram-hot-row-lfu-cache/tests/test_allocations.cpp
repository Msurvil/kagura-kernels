#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "support.hpp"

#include <new>

namespace {
std::size_t calls = 0;
std::size_t requested = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    ++calls;
    requested += size;
    if (!size) size = 1;
    void* ptr;
    if (alignment == 0) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        ptr = std::aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
#endif
    }
    if (!ptr) throw std::bad_alloc{};
    return ptr;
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
void* operator new(std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

using namespace ngram;

int main() {
    for (auto policy : {Policy::lfu, Policy::w_tinylfu}) {
        const auto config = test::exact(8, 2048, policy, 16, 13);
        const auto before = calls;
        const auto bytes_before = requested;
        HotRowCache cache(config);
        CHECK(calls == before + 1);
        CHECK(requested - bytes_before + sizeof(cache) == config.budget_bytes);
        std::array<RowId, 128> ids{};
        std::array<RowView, 128> views;
        std::array<std::size_t, 128> misses{};
        std::array<RowInput, 128> rows{};
        std::array<InsertResult, 128> results{};
        const auto bytes = test::row<2048>(42);
        for (std::size_t i = 0; i < 500; ++i) {
            for (std::size_t j = 0; j < ids.size(); ++j) {
                ids[j] = (i + j / 2) % 1024;
                rows[j] = {ids[j], bytes};
            }
            CHECK(cache.lookup_batch(ids, views, misses) <= ids.size() / 2);
            (void)cache.insert_batch(rows, results);
            for (auto& view : views) view.reset();
            CHECK(cache.insert_batch(rows) == ids.size());
            auto pin = cache.lookup(ids.back());
            CHECK(pin);
            CHECK(cache.insert(ids.back(), bytes) == InsertResult::busy);
            pin.reset();
            CHECK(cache.insert(ids.back(), bytes) == InsertResult::updated);
        }
        CHECK(calls == before + 1);
    }
}
