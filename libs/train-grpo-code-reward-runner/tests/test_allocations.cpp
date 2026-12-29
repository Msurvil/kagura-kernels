#include "grpo/advantage.hpp"
#include "grpo/reward.hpp"
#include "test.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* counted(void* memory) {
    if (!memory) {
        throw std::bad_alloc();
    }
    allocations.fetch_add(1, std::memory_order_relaxed);
    return memory;
}
} // namespace

void* operator new(std::size_t size) {
    return counted(std::malloc(size ? size : 1));
}
void* operator new[](std::size_t size) {
    return ::operator new(size);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    return counted(_aligned_malloc(size ? size : 1, align));
#else
    void* memory = nullptr;
    if (posix_memalign(&memory, align, size ? size : 1) != 0) {
        throw std::bad_alloc();
    }
    return counted(memory);
#endif
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return ::operator new(size, alignment);
}
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace std::chrono_literals;
    const auto baseline = allocations.load();
    ::operator delete(::operator new(8));
    CHECK(allocations.load() == baseline + 1);

    const auto before = allocations.load();
    const grpo::CodeRewardEvaluator evaluator;
    grpo::Evaluation input;
    input.compiled = true;
    input.total = 32;
    input.runtime = 10ms;
    input.runtime_budget = 15ms;
    input.byte_budget = 42;
    std::array<double, grpo::max_group_size> scores{};
    std::array<double, grpo::max_group_size> out{};
    double checksum = 0;
    for (unsigned repeat = 0; repeat < 1000; ++repeat) {
        for (unsigned i = 0; i < scores.size(); ++i) {
            input.passed = i;
            input.source_bytes = repeat + i;
            scores[i] = evaluator.evaluate(input).value();
        }
        for (const auto mode : {grpo::AdvantageMode::standard, grpo::AdvantageMode::rank,
                                grpo::AdvantageMode::clipped}) {
            grpo::normalize_advantages(scores, out, {mode});
            checksum += out.back();
        }
    }
    CHECK(checksum > 0);
    CHECK(allocations.load() == before);
}
