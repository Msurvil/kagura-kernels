#include "check.hpp"

#include <atomic>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace test {

constinit std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    test::allocations.fetch_add(1, std::memory_order_relaxed);
    bytes = bytes == 0 ? 1 : bytes;
    void* p;
    if (alignment == 0) {
        p = std::malloc(bytes);
    } else {
#if defined(_MSC_VER)
        p = _aligned_malloc(bytes, alignment);
#else
        const auto padding = (alignment - bytes % alignment) % alignment;
        if (bytes > std::numeric_limits<std::size_t>::max() - padding) {
            throw std::bad_alloc{};
        }
        p = std::aligned_alloc(alignment, bytes + padding);
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    constexpr auto dim = prefill::max_head_dim;
    std::array<float, dim> row{}, out{};
    std::array<prefill::BFloat16, dim> bf{};
    std::array<prefill::Split, 64> parts{};
    std::array<double, dim> gold{};
    const std::array scores{4.0f};
    row.fill(0.5f);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        parts[i] = prefill::Split::from_lse(row, static_cast<double>(i) / 16);
    }
    const auto initial = test::allocations.load();
    for (const auto backend : test::available_backends()) {
        prefill::Accumulator stream(dim, backend);
        for (const auto& part : parts) {
            CHECK(stream.add(part) == prefill::Status::ok);
        }
        CHECK(stream.finish(out) && stream.finish(bf));
        for (const auto order : test::orders) {
            CHECK(prefill::merge(parts, out, order, backend));
            CHECK(prefill::merge(parts, bf, order, backend));
            CHECK(out.back() == 0.5f && static_cast<float>(bf.front()) == 0.5f);
        }
        CHECK(prefill::attention_chunk(scores, row, out, backend));
        CHECK(prefill::attention_reference(scores, row, gold));
    }
    CHECK(test::allocations.load() == initial);
}
