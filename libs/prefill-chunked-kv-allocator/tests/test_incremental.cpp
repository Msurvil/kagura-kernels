#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 4; cfg.total_pages = 8; cfg.max_sequences = 2; cfg.max_context_tokens = 24;
    ChunkedKVAllocator allocator(cfg);
    auto first = test_support::make_tokens(3, 100);
    auto second = test_support::make_tokens(5, 103);
    test_support::require_ok(allocator.reserve_chunk(9, first.size()));
    test_support::require_ok(allocator.commit_chunk(9, std::span<const std::uint64_t>(first)));
    assert(allocator.sequence_pages(9) == 1);
    test_support::require_ok(allocator.reserve_chunk(9, second.size()));
    test_support::require_ok(allocator.commit_chunk(9, std::span<const std::uint64_t>(second)));
    assert(allocator.sequence_tokens(9) == 8);
    assert(allocator.sequence_pages(9) == 2);
    assert(allocator.invariant_holds());
}
