// SPDX-License-Identifier: MIT
#include "utf8_unicode_normalizer.hpp"

#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    constexpr std::string_view good = "We'd like 123 tokens, some 漢字 and emoji 🙂.\n";
    constexpr std::string_view bad = "A long malformed sequence in the middle \xf0\x90 and a tail \xed";
    const auto before = allocations;
    if (!utf8::validate_utf8(good).valid || utf8::validate_utf8(bad).valid) return 1;
    std::size_t encoded = 0;
    utf8::for_each_codepoint(good, [&](char32_t cp) {
        char out[4];
        encoded += utf8::encode_utf8(cp, out);
    });
    std::size_t split = 0;
    utf8::pretokenize_scan(good, [&](std::string_view span) { split += span.size(); });
    std::size_t cleaned = 0;
    utf8::utf8_sanitize_lossy(bad, [&](std::string_view span) { cleaned += span.size(); });
    if (encoded != good.size() || split != good.size() || cleaned != bad.size() + 3) return 2;
    return before == allocations ? 0 : 3;
}
