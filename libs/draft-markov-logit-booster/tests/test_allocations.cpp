#include "test_support.hpp"

#include <atomic>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes) {
    ++test::allocations;
    if (void* memory = std::malloc(bytes ? bytes : 1)) {
        return memory;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++test::allocations;
    const auto boundary = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* memory = _aligned_malloc(bytes ? bytes : 1, boundary);
#else
    const auto padded = ((bytes ? bytes : 1) + boundary - 1) / boundary * boundary;
    void* memory = std::aligned_alloc(boundary, padded);
#endif
    if (!memory) {
        throw std::bad_alloc{};
    }
    return memory;
}

void free_aligned(void* memory) noexcept {
#ifdef _MSC_VER
    _aligned_free(memory);
#else
    std::free(memory);
#endif
}

} // namespace test

void* operator new(std::size_t bytes) { return test::allocate(bytes); }
void* operator new[](std::size_t bytes) { return test::allocate(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t bytes, std::align_val_t a) { return test::allocate_aligned(bytes, a); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return test::allocate_aligned(bytes, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    constexpr dm::Token vocabulary = 131072;
    const std::vector<float> input(vocabulary, -1.0f);
    std::vector<float> output(vocabulary);
    constexpr std::array<dm::Token, 10> ids{1, 2, 3, 6, 7, 8, 9, 12, 0, vocabulary - 1};
    std::array<float, ids.size()> shortlist{};
    for (auto backend : {dm::Backend::automatic, dm::Backend::scalar}) {
        const auto start = test::allocations.load();
        dm::TransitionCounter counter({.vocabulary_size = vocabulary, .bigram_capacity = 32,
            .trigram_capacity = 64});
        dm::LogitBooster booster({.backend = backend});
        const auto bytes = counter.stats().storage_bytes;
        CHECK(bytes > 0 && bytes < 32 * 1024);
        const auto ready = test::allocations.load();
        CHECK(ready > start);
        dm::Features features{};
        for (dm::Token i = 0; i < 4000; ++i) {
            const dm::Token token = i % 4 == 0 ? i : i % 4;
            const auto bias = counter.lookup();
            if (i < 32) {
                CHECK(booster.boost(input, output, bias, &features));
                CHECK(booster.learn(bias, output, token));
                CHECK(booster.add_bias(output, bias));
            }
            shortlist.fill(0);
            CHECK(booster.add_bias(shortlist, bias, ids));
            CHECK(booster.boost(shortlist, shortlist, bias, &features, ids));
            CHECK(booster.learn(bias, shortlist, ids[i % ids.size()], ids));
            CHECK(counter.accept(token));
        }
        CHECK(test::allocations.load() == ready);
        CHECK(counter.stats().storage_bytes == bytes);
        CHECK(counter.stats().bigram_rows == 32 && counter.stats().trigram_rows == 64);
    }
}
