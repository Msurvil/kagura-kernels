// SPDX-License-Identifier: MIT
#include <unigram/unigram.hpp>

#include <cstdlib>
#include <iostream>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    const unigram::PieceTrie trie({{"a", -1}, {"aa", -2}, {"aaa", -2}});
    const std::string input = std::string(3000, 'a') + "\xff";
    unigram::ViterbiScratch scratch(input.size());
    const auto before = allocations;
    for (int i = 0; i < 1000; ++i) {
        const auto ids = unigram::encode_viterbi(trie, input, scratch);
        if (ids.size() != 1001 || ids[0] != 2 || ids.back() != trie.byte_id(255)) {
            return 1;
        }
    }
    const auto count = allocations - before;
    std::cout << count << " allocations in 1000 Viterbi calls\n";
    return count == 0 ? 0 : 1;
}
