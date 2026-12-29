#include "test_common.hpp"
int main() {
    ChunkedKVAllocator::Config cfg;
    cfg.page_size = 8; cfg.total_pages = 16; cfg.max_sequences = 4; cfg.max_context_tokens = 64;
    auto tokens = test_support::make_tokens(24, 77);
    ChunkedKVAllocator a(cfg), b(cfg);
    test_support::require_ok(a.reserve_chunk(3, tokens.size()));
    test_support::require_ok(b.reserve_chunk(3, tokens.size()));
    auto ar = a.commit_chunk(3, std::span<const std::uint64_t>(tokens));
    auto br = b.commit_chunk(3, std::span<const std::uint64_t>(tokens));
    test_support::require_ok(ar); test_support::require_ok(br);
    assert(ar.newly_allocated_pages.size() == br.newly_allocated_pages.size());
    assert(a.stats().pinned_pages == b.stats().pinned_pages);
    assert(a.invariant_holds() && b.invariant_holds());
}
