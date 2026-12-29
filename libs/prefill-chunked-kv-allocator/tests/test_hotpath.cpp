#include "test_common.hpp"
#include <new>
#include <cstdlib>
namespace {
std::size_t allocations = 0;
}
void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 4; cfg.total_pages = 32; cfg.max_sequences = 4; cfg.max_context_tokens = 64;
    ChunkedKVAllocator allocator(cfg);
    const auto before = allocations;
    auto tokens = test_support::make_tokens(8, 4);
    test_support::require_ok(allocator.reserve_chunk(1, tokens.size()));
    test_support::require_ok(allocator.commit_chunk(1, std::span<const std::uint64_t>(tokens)));
    assert(allocations == before + 1); // the token vector is the only post-construction allocation
    assert(allocator.invariant_holds());
}
