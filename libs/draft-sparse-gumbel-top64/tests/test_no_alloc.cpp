#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> guard{false};
std::atomic<unsigned> allocations{0};
}

void* operator new(std::size_t size) {
    if (guard.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc();
    }
    if (void* pointer = std::malloc(size == 0U ? 1U : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
    std::array<float, 4096> probabilities{};
    probabilities.fill(1.0F / static_cast<float>(probabilities.size()));
    (void)draft_sparse_gumbel_top64::avx2_available();
    guard.store(true, std::memory_order_relaxed);
    bool completed = true;
    try {
        const auto scalar = draft_sparse_gumbel_top64::sample_gumbel_top_k_scalar(
            probabilities, 99, draft_sparse_gumbel_top64::kMaxTopK);
        const auto fast = draft_sparse_gumbel_top64::sample_gumbel_top_k(
            probabilities, 99, draft_sparse_gumbel_top64::kMaxTopK);
        completed = scalar.count == draft_sparse_gumbel_top64::kMaxTopK &&
                    fast.count == draft_sparse_gumbel_top64::kMaxTopK;
    } catch (const std::bad_alloc&) {
        completed = false;
    }
    guard.store(false, std::memory_order_relaxed);
    require_test(completed && allocations.load(std::memory_order_relaxed) == 0,
                 "zero sampler hot-path allocations");
    return 0;
}
