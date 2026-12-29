#include "support.hpp"

#include <limits>
#include <new>

namespace test {

std::size_t allocations{};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(std::max<std::size_t>(1, bytes))) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t requested) {
    const auto alignment = static_cast<std::size_t>(requested);
    const auto extra = alignment + sizeof(void*);
    if (bytes > std::numeric_limits<std::size_t>::max() - extra) {
        throw std::bad_alloc{};
    }
    void* raw = test::allocate(bytes + extra);
    void* result = static_cast<char*>(raw) + sizeof(void*);
    auto space = bytes + alignment;
    std::align(alignment, bytes, result, space);
    static_cast<void**>(result)[-1] = raw;
    return result;
}

void release_aligned(void* ptr) noexcept {
    if (ptr != nullptr) {
        std::free(static_cast<void**>(ptr)[-1]);
    }
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    const auto initial = test::allocations;
    dsna::SuffixIndex index;
    dsna::ProposalArbiter arbiter;
    test::Draft draft;
    const auto setup = test::allocations;
    CHECK(setup > initial);
    for (std::size_t i = 0; i < dsna::window + 200; ++i) {
        index.push(static_cast<dsna::Token>(i % 43));
        const auto candidates = index.lookup(8);
        const auto p = arbiter.propose(candidates.view(), 8, 0.8, draft);
        arbiter.observe(p, p.primary.view());
    }
    CHECK(arbiter.telemetry().neural_calls > 0 && arbiter.telemetry().neural_calls_avoided > 0);
    const dsna::Candidate prefix[]{test::candidate(16, 2)};
    arbiter.reset();
    const auto stitch = arbiter.propose(prefix, 6, 0.85, draft);
    CHECK(stitch.mode == dsna::Mode::HybridStitch);
    arbiter.observe(stitch, stitch.primary.view());
    dsna::ProposalArbiter tree({10000, 0, 0, 1});
    const dsna::Candidate weak[]{test::candidate(2, 5)};
    const auto branch = tree.propose(weak, 5, 0.6, draft);
    CHECK(branch.two_branches);
    tree.observe(branch, branch.alternate());
    index.clear();
    CHECK(test::allocations == setup);
}
