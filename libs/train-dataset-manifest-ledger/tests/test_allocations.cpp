#include "support.hpp"

#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto n = static_cast<std::size_t>(alignment);
    if (!size) size = 1;
#ifdef _WIN32
    if (void* ptr = _aligned_malloc(size, n)) return ptr;
#else
    if (size > std::numeric_limits<std::size_t>::max() - (n - 1)) throw std::bad_alloc{};
    if (void* ptr = std::aligned_alloc(n, ((size + n - 1) / n) * n)) return ptr;
#endif
    throw std::bad_alloc{};
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    tdml::ManifestLedger ledger;
    auto input = test::records(513);
    input.front().shard_id.append(200, 'X');
    ledger.append(input);
    input.back().source_tag.append(512, 'a');
    const auto& snapshot = ledger.append(input);
    const auto anchor = ledger.head_sha256();

    const auto before = allocations;
    test::check(before > 0);
    for (const auto& shard : snapshot.shards()) {
        const auto path = snapshot.tree().proof_for(shard.shard_id);
        test::check(tdml::verify_proof(shard, path, snapshot.dataset_merkle_root()));
        tdml::Sha256 hash;
        hash.update(shard.source_tag);
        test::check(hash.digest() == tdml::sha256(shard.source_tag));
    }
    test::check(ledger.find(anchor) == &snapshot);
    test::check(ledger.verify(anchor));
    test::check(allocations == before);
}
