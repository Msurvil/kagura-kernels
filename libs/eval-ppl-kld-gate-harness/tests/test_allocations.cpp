#include "check.hpp"
#include "ppl_gate/gate.hpp"

#include <array>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

inline std::size_t allocations = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (!n) n = 1;
    void* ptr;
    if (!alignment) {
        ptr = std::malloc(n);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(n, alignment);
#else
        ptr = std::aligned_alloc(alignment, ((n + alignment - 1) / alignment) * alignment);
#endif
    }
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    std::array<float, 4099> a{}, b{};
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 200) - 100;
        b[i] = a[i] + static_cast<float>(i % 7) / 9;
    }
    ppl_gate::Suite suite;
    for (int i = 0; i < 12; ++i) suite.prompts.push_back({"code", std::to_string(i)});
    for (int j = 0; j < 9; ++j) suite.stages.push_back(std::to_string(j));
    for (auto backend : {ppl_gate::Backend::automatic, ppl_gate::Backend::scalar}) {
        ppl_gate::QuantRegressionGate gate(suite, {}, backend);
        const auto before = test::allocations;
        for (std::size_t i = 0; i < 12; ++i) {
            for (std::size_t j = 0; j < 9; ++j) {
                const auto sample = gate.observe(i, j, a, b, 199 - i - j);
                test::require(sample.full_kl > 0);
            }
        }
        test::require(test::allocations == before);
        test::require(gate.finish("checked").overall.count == 108);
        test::require(test::allocations > before);
    }
}
