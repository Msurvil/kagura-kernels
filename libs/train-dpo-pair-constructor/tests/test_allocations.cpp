#include <dpo/builder.hpp>

#include "check.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (n > std::numeric_limits<std::size_t>::max() - a) {
        throw std::bad_alloc{};
    }
#ifdef _MSC_VER
    void* p = _aligned_malloc(n == 0 ? a : n, a);
#else
    void* p = std::aligned_alloc(a, n == 0 ? a : (n + a - 1) / a * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace dpo;
    std::array<std::string, 128> ids;
    std::array<Candidate, 128 * 12> rows{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = "completion-or-prompt-identifier-" + std::to_string(i);
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = {ids[i % ids.size()], ids[i / ids.size()], ids[i / ids.size()],
                   double(i / ids.size()), 100};
    }
    Builder builder;
    builder.reserve(rows.size(), ids.size() * 5);
    for (auto mode : {Strategy::AllValidMargins, Strategy::BestVsHardNegative,
                      Strategy::BestVsWorst}) {
        for (std::uint64_t seed = 0; seed < 3; ++seed) {
            const auto before = allocations;
            const auto data = builder.build(rows, {.strategy = mode, .max_pairs_per_prompt = 5,
                                                   .seed = seed});
            CHECK(allocations == before);
            CHECK(data.pairs.size() == ids.size() * (mode == Strategy::AllValidMargins ? 5 : 1));
            CHECK(data.diagnostics.validation_prompts == 13);
        }
    }
}
