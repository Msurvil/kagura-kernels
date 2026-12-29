#include "test_common.hpp"
#include <random>
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 8; cfg.total_pages = 96; cfg.max_sequences = 32; cfg.max_context_tokens = 128;
    ChunkedKVAllocator allocator(cfg);
    std::mt19937_64 rng(1234567);
    for (std::size_t round = 0; round < 12000; ++round) {
        const std::uint64_t id = rng() % 24;
        if (allocator.contains_sequence(id)) {
            if (rng() % 5 == 0) {
                test_support::require_ok(allocator.release_sequence(id));
            } else {
                const std::size_t used = allocator.sequence_tokens(id);
                if (used < cfg.max_context_tokens) {
                    const std::size_t length = 1 + (rng() % 24);
                    const std::size_t bounded = std::min(length, cfg.max_context_tokens - used);
                    if (allocator.reserve_chunk(id, bounded)) {
                        auto tokens = test_support::make_tokens(bounded, (id % 3 == 0) ? 700 : rng());
                        auto committed = allocator.commit_chunk(id, std::span<const std::uint64_t>(tokens));
                        if (!committed) test_support::require_ok(allocator.release_sequence(id));
                    }
                }
            }
        } else {
            const std::size_t length = 1 + (rng() % 24);
            if (!allocator.reserve_chunk(id, length)) continue;
            auto tokens = test_support::make_tokens(length, (id % 3 == 0) ? 700 : rng());
            auto committed = allocator.commit_chunk(id, std::span<const std::uint64_t>(tokens));
            if (!committed) test_support::require_ok(allocator.release_sequence(id));
        }
        assert(allocator.invariant_holds());
    }
    for (std::uint64_t id = 0; id < 24; ++id) if (allocator.contains_sequence(id)) test_support::require_ok(allocator.release_sequence(id));
    assert(allocator.invariant_holds());
}
