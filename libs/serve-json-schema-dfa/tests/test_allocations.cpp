#include "check.hpp"

#include <atomic>
#include <limits>
#include <new>

namespace {
std::atomic<std::size_t> count{};

void* allocate_bytes(std::size_t bytes) {
    count.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    auto a = static_cast<std::size_t>(alignment);
    if (bytes > std::numeric_limits<std::size_t>::max() - a - sizeof(void*)) throw std::bad_alloc();
    std::size_t space = bytes + a;
    void* base = ::allocate_bytes(space + sizeof(void*));
    void* p = static_cast<char*>(base) + sizeof(void*);
    void* result = std::align(a, bytes, p, space);
    static_cast<void**>(result)[-1] = base;
    return result;
}
void free_aligned(void* p) noexcept {
    if (p) std::free(static_cast<void**>(p)[-1]);
}
} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    auto dfa = serve_json::Dfa::compile(R"({"items":{"properties":{"k":{"pattern":"^[a-z]+$"}},
                                             "required":["k"],"additionalProperties":false}})");
    std::vector<std::string> vocab;
    for (unsigned i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    while (vocab.size() < 32768) vocab.push_back("abcdef" + std::to_string(vocab.size()));
    std::string_view doc = R"([{"k":"abc"},{"k":"\u0078yz"}])";
    serve_json::TokenMaskEngine engine(dfa, std::move(vocab), 2);
    std::vector<std::uint64_t> mask(engine.mask_words());
    auto before = count.load();
    for (unsigned i = 0; i < 4; ++i) {
        auto s = engine.start();
        for (unsigned char b : doc) {
            engine.compute_mask(s, mask);
            engine.compute_mask(s, mask);
            test::check(test::bit(mask, b));
            test::check(engine.advance_token(s, b));
        }
        test::check(engine.accepting(s));
    }
    test::check(count.load() == before);
    return 0;
}
