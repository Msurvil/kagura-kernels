// SPDX-License-Identifier: MIT
#include <paged_kv/prefix_hash.hpp>

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
} // namespace

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace paged_kv;
    PrefixHashIndex index(1, 16);
    std::array<Token, 16> page{};
    std::array<PhysicalPageId, 1> out{};
    const auto before = allocations;
    for (Token i = 0; i < 1000; ++i) {
        page[0] = i;
        const auto key = index.make_key({}, page);
        if (index.insert(key, i).status != InsertStatus::Inserted ||
            index.insert(key, i).status != InsertStatus::Retained ||
            index.insert(index.make_key({}, page, 1), i).status != InsertStatus::Full ||
            index.match_longest_prefix(page, out) != 1 || out[0] != i ||
            !index.release(key) || !index.release(key) || index.lookup(key)) {
            return EXIT_FAILURE;
        }
    }
    return allocations == before ? EXIT_SUCCESS : EXIT_FAILURE;
}
