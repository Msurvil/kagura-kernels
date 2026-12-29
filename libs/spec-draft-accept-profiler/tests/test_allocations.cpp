#include "spec_draft/model.hpp"
#include "spec_draft/profiler.hpp"
#include "check.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(align);
    if (!bytes) bytes = 1;
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, alignment);
#else
    void* ptr = std::aligned_alloc(alignment, ((bytes - 1) / alignment + 1) * alignment);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc();
}

void release_aligned(void* ptr) noexcept {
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
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace spec_draft;
    const auto before = allocations;
    RoundProfiler p({100, max_window});
    for (std::size_t i = 0; i < 100'000; ++i) {
        const auto k = i % max_depth + 1;
        CHECK(p.ingest({k, i % (k + 1), i, 70, 5, 1, i % 2 ? "code" : "long phase name for text"})
              == Status::ok);
        if (i % 1000 == 0) CHECK(p.analyze().geometric_mean_committed >= 1.0);
    }
    CHECK(p.ingest({0, 1, 0, 0}) == Status::invalid_acceptance);
    CHECK(p.phases().size() == 2 && p.drift().ready && p.totals().committed() >= 100'000);
    const Model model{p.totals().alpha(), 0.1, 1.0};
    CHECK(model.optimal(std::array{1.1, 1.2, 1.3}).has_value());
    CHECK(allocations == before);
}
