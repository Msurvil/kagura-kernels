#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 4; cfg.total_pages = 12; cfg.max_sequences = 4; cfg.max_context_tokens = 32;
    ChunkedKVAllocator allocator(cfg);
    auto a = test_support::make_tokens(3, 1);
    auto b = test_support::make_tokens(6, 50);
    test_support::require_ok(allocator.reserve_chunk(1, a.size()));
    test_support::require_ok(allocator.commit_chunk(1, std::span<const std::uint64_t>(a)));
    test_support::require_ok(allocator.reserve_chunk(1, b.size()));
    auto result = allocator.commit_chunk(1, std::span<const std::uint64_t>(b));
    test_support::require_ok(result);
    assert(allocator.sequence_tokens(1) == 9);
    assert(allocator.sequence_pages(1) == 3);
    assert(result.newly_allocated_pages.size() == 2);
    assert(allocator.invariant_holds());
    test_support::require_ok(allocator.release_sequence(1));
    assert(allocator.invariant_holds());
}
