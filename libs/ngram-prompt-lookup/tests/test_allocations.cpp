// SPDX-License-Identifier: MIT
#include <ngram/prompt_lookup.hpp>

#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>

namespace {
std::atomic<std::size_t> calls{0};
}

void* operator new(std::size_t bytes) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace ngram;
    PromptLookup lookup({1, 6, 16, true, 8});
    const auto before = calls.load();
    lookup.reserve(512);
    const auto reserved = calls.load();
    if (reserved == before) return 1; // confirm that the counter intercepted reserve()
    std::size_t checksum = 0;
    for (int round = 0; round < 32; ++round) {
        for (Token i = 0; i < 64; ++i) {
            // The same six-token suffix is followed by thirteen different IDs.
            const std::array<Token, 7> block{i % 7, 1, 2, 3, 4, 5, 6};
            if (!lookup.append(i % 13) || !lookup.append(block)) return 1;
            checksum += lookup.propose().tokens.size();
            const auto drafts = lookup.propose_top();
            if (i >= 8 && drafts.candidates.size() != 8) return 1;
            checksum += drafts.nodes.size();
            const auto branches = lookup.propose_top(GroupBy::next_token);
            if (i >= 8 && branches.candidates.size() != 8) return 1;
            checksum += branches.candidates.size();
        }
        if (lookup.append(1) || !lookup.rollback(50) || !lookup.truncate(10)) return 1;
        lookup.clear();
    }
    const auto delta = calls.load() - reserved;
    std::cout << delta << " allocations after reserve, checksum " << checksum << '\n';
    return delta == 0 && checksum != 0 ? 0 : 1;
}
