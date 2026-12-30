#include "check.hpp"

#include <cstdlib>
#include <limits>
#include <memory>
#include <new>

namespace tests {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    const auto boundary = static_cast<std::size_t>(alignment);
    if (bytes > std::numeric_limits<std::size_t>::max() - boundary - sizeof(void*))
        throw std::bad_alloc();
    std::size_t space = bytes + boundary;
    void* raw = tests::allocate(space + sizeof(void*));
    void* start = static_cast<char*>(raw) + sizeof(void*);
    void* result = std::align(boundary, bytes, start, space);
    static_cast<void**>(result)[-1] = raw;
    return result;
}

void aligned_free(void* p) {
    if (p) std::free(static_cast<void**>(p)[-1]);
}
} // namespace tests

void* operator new(std::size_t n) { return tests::allocate(n); }
void* operator new[](std::size_t n) { return tests::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return tests::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return tests::aligned_allocate(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { tests::aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { tests::aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { tests::aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { tests::aligned_free(p); }

int main() {
    const auto start = tests::allocations;
    for (unsigned i = 0; i < 2000; ++i) {
        CHECK(reward_core::compare("\\boxed{(x+1)^2}", "x^2+2x+1", i).equivalent);
        CHECK(reward_core::compare("\\sqrt{2}", "2^0.5").equivalent);
        CHECK(reward_core::evaluate("\\frac{17}{23} + 6.7e-3"));
        CHECK(!reward_core::evaluate("((1+"));
        const auto tap = reward_core::grade_code("1..2\nok\nnot ok", {12, 1, 0});
        const auto xml = reward_core::grade_code("<testsuites><testsuite tests='3'/></testsuites>");
        const auto ctest = reward_core::grade_code("75% tests passed, 1 tests failed out of 4");
        CHECK(tap && xml && ctest && reward_core::better(xml, ctest));
        CHECK(!reward_core::grade_code("<testsuite tests='NaN'/>"));
    }
    CHECK(tests::allocations == start);
}
