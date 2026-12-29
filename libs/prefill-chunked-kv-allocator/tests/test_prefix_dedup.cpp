#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 4; cfg.total_pages = 12; cfg.max_sequences = 4; cfg.max_context_tokens = 32;
    ChunkedKVAllocator allocator(cfg);
    auto tokens = test_support::make_tokens(8, 11);
    test_support::require_ok(allocator.reserve_chunk(1, tokens.size()));
    test_support::require_ok(allocator.commit_chunk(1, std::span<const std::uint64_t>(tokens)));
    test_support::require_ok(allocator.reserve_chunk(2, tokens.size()));
    auto second = allocator.commit_chunk(2, std::span<const std::uint64_t>(tokens));
    test_support::require_ok(second);
    assert(second.reused_tokens == 8);
    assert(second.newly_allocated_pages.empty());
    assert(allocator.stats().pinned_pages == 2);
    test_support::require_ok(allocator.release_sequence(1));
    test_support::require_ok(allocator.release_sequence(2));
    assert(allocator.invariant_holds());
}
