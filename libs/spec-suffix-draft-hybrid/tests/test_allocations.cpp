#include "spec_suffix/hybrid_draft_router.hpp"
#include "support.hpp"

#include <array>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto boundary = static_cast<std::size_t>(align);
#ifdef _WIN32
    void* p = _aligned_malloc(bytes ? bytes : 1, boundary);
#else
    const auto size = bytes ? bytes : 1;
    void* p = std::aligned_alloc(boundary, ((size - 1) / boundary + 1) * boundary);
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

using namespace checks;

int main() {
    SuffixAutomaton sam(4096);
    std::array<Token, 12> out{};
    std::size_t calls = 0;
    RouterConfig config;
    config.blend = true;
    HybridDraftRouter router(config, [&](auto, auto, auto destination) {
        ++calls;
        std::ranges::fill(destination, 12U);
        return destination.size();
    });
    const std::size_t before = allocations;
    CHECK(before > 0);
    for (Token i = 0; i < 32768; ++i) {
        sam.extend((i % 97 == 0) ? i : i % 7);
        const auto draft = router.draft(sam, out);
        CHECK(draft.tokens.size() == out.size());
        router.finish(4, 5);
    }
    sam.reset();
    CHECK(allocations == before);
    CHECK(calls > 0);
    CHECK(router.telemetry().suffix.rounds > 0);
    CHECK(router.telemetry().neural.rounds > 0);
}
