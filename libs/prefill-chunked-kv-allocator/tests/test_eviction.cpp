#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 2; cfg.total_pages = 3; cfg.max_sequences = 8; cfg.max_context_tokens = 16;
    ChunkedKVAllocator allocator(cfg);
    for (std::uint64_t id = 0; id < 3; ++id) {
        auto t = test_support::make_tokens(2, id + 1);
        test_support::require_ok(allocator.reserve_chunk(id, t.size()));
        test_support::require_ok(allocator.commit_chunk(id, std::span<const std::uint64_t>(t)));
        test_support::require_ok(allocator.release_sequence(id));
    }
    assert(allocator.cached_pages() <= 3);
    auto fresh = test_support::make_tokens(4, 99);
    test_support::require_ok(allocator.reserve_chunk(10, fresh.size()));
    auto result = allocator.commit_chunk(10, std::span<const std::uint64_t>(fresh));
    test_support::require_ok(result);
    assert(allocator.invariant_holds());
}
