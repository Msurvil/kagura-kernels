#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 4; cfg.total_pages = 8; cfg.max_sequences = 4; cfg.max_context_tokens = 32;
    ChunkedKVAllocator allocator(cfg);
    auto tokens = test_support::make_tokens(6);
    test_support::require_ok(allocator.reserve_chunk(7, tokens.size()));
    auto committed = allocator.commit_chunk(7, std::span<const std::uint64_t>(tokens));
    test_support::require_ok(committed);
    assert(committed.newly_allocated_pages.size() == 2);
    assert(allocator.sequence_tokens(7) == 6);
    assert(allocator.sequence_pages(7) == 2);
    assert(allocator.invariant_holds());
    test_support::require_ok(allocator.release_sequence(7));
    assert(allocator.cached_pages() == 1);
    assert(allocator.invariant_holds());
}
