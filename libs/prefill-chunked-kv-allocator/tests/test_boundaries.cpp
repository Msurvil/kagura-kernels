#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 16; cfg.total_pages = 4; cfg.max_sequences = 2; cfg.max_context_tokens = 32;
    ChunkedKVAllocator allocator(cfg);
    auto t = test_support::make_tokens(32);
    test_support::require_ok(allocator.reserve_chunk(1, 32));
    test_support::require_ok(allocator.commit_chunk(1, std::span<const std::uint64_t>(t)));
    assert(allocator.sequence_pages(1) == 2);
    auto failed = allocator.reserve_chunk(1, 1);
    assert(failed.error == ChunkedKVAllocator::Error::context_exceeded);
    test_support::require_ok(allocator.release_sequence(1));
    assert(!allocator.contains_sequence(99));
    auto rejected = allocator.reserve_chunk(99, 33);
    assert(rejected.error == ChunkedKVAllocator::Error::context_exceeded);
    assert(!allocator.contains_sequence(99));
    assert(allocator.invariant_holds());
}
