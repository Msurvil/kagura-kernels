#include "common.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;
std::size_t aligned_size = 0;
std::uintptr_t aligned_address = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) {
        size = 1;
    }
    if (size > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
#ifdef _WIN32
    void* p = _aligned_malloc(size, a);
#else
    void* p = std::aligned_alloc(a, (size + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    if (a == 64) {
        aligned_size = size;
        aligned_address = reinterpret_cast<std::uintptr_t>(p);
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

int main() {
    for (unsigned tiers : {4u, 16u}) {
        const auto map = test::make_map(7, 35, tiers);
        REQUIRE(aligned_size == ((7 * 35 * map.bits_per_entry() + 31) / 32) * 4u);
        REQUIRE(aligned_address != 0 && aligned_address % 64 == 0);
        const auto digest = map.fingerprint();
        std::array<fpm::Expert, 64> input{};
        std::array<fpm::Tier, 64> output{};
        for (unsigned i = 0; i < input.size(); ++i) {
            input[i] = {i % 7, (i * 3) % 35};
        }
        const auto before = allocations;
        for (unsigned pass = 0; pass < 1000; ++pass) {
            for (const auto key : input) {
                const auto expected = test::reference(key.layer, key.expert_id, tiers);
                REQUIRE(map.lookup(key.layer, key.expert_id) == expected);
                REQUIRE(map.at(key.layer, key.expert_id) == expected);
            }
            const auto n = 8 + pass % 57;
            const auto keys = std::span{input}.first(n);
            REQUIRE(map.lookup_batch(keys, output, fpm::BatchBackend::scalar));
            REQUIRE(map.lookup_batch(keys, output));
            REQUIRE(!map.lookup_batch(keys, {}));
            REQUIRE(map.fingerprint() == digest);
        }
        REQUIRE(before == allocations);
    }
}
