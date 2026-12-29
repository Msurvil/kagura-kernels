#include "prefill_chunked_kv_allocator/allocator.hpp"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

int main() {
    using Allocator = prefill_chunked_kv_allocator::ChunkedKVAllocator;
    Allocator::Config cfg;
    cfg.page_size = 16; cfg.total_pages = 4096; cfg.max_sequences = 512; cfg.max_context_tokens = 131072;
    Allocator allocator(cfg);
    constexpr std::size_t prompt_tokens = 4096;
    std::vector<std::uint64_t> prompt(prompt_tokens);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + (i % 257);
    constexpr std::size_t requests = 128;
    const auto start = std::chrono::steady_clock::now();
    std::size_t reused = 0;
    std::size_t allocated = 0;
    for (std::uint64_t id = 0; id < requests; ++id) {
        allocator.reserve_chunk(id, prompt.size());
        auto result = allocator.commit_chunk(id, std::span<const std::uint64_t>(prompt));
        reused += result.reused_tokens;
        allocated += result.newly_allocated_pages.size();
    }
    const auto finish = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(finish - start).count();
    std::cout << "requests=" << requests << " pages_allocated=" << allocated
              << " reused_tokens=" << reused << " ns_per_page=" << (ns / (allocated + reused / cfg.page_size))
              << " savings_ratio=" << (1.0 - static_cast<double>(allocated) /
                                         static_cast<double>(requests * (prompt_tokens / cfg.page_size))) << '\n';
    return allocator.invariant_holds() ? 0 : 1;
}
