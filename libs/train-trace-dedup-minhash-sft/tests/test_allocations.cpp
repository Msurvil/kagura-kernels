#include "check.hpp"
#include "trace_dedup/content.hpp"
#include "trace_dedup/minhash.hpp"

#include <atomic>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* ptr = std::malloc(n ? n : 1)) return ptr;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (!n) n = 1;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(n, a);
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc();
    void* ptr = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (!ptr) throw std::bad_alloc();
    return ptr;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }

int main() {
    using namespace trace_dedup;
    constexpr auto text = "/* test */ int square(int x) { return x * x; } // done";
    std::array<char, 256> buffer{};
    std::array<Shingle, 256> workspace{};
    const auto before = allocations.load();
    const MinHasher hasher;
    for (auto unit : {Unit::token, Unit::byte}) {
        const auto normalized = normalize_into(text, buffer);
        CHECK(hash64(normalized) != 0 && sha256(normalized) != Digest{});
        const auto keys = shingles_into(normalized, workspace, {5, unit});
        CHECK(keys.size() > 5 && jaccard(keys, keys) == 1);
        const auto sig = hasher.signature(keys);
        CHECK(MinHasher::estimate(sig, sig) == 1);
    }
    CHECK(allocations.load() == before);
}
