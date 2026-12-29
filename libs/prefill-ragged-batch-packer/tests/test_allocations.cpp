#include "check.hpp"

#include <atomic>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* counted(void* p) {
    if (!p) throw std::bad_alloc{};
    allocations.fetch_add(1, std::memory_order_relaxed);
    return p;
}

void* aligned(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    if (n == 0) n = 1;
#ifdef _MSC_VER
    return test::counted(_aligned_malloc(n, a));
#else
    if (n > (std::numeric_limits<std::size_t>::max)() - (a - 1)) throw std::bad_alloc{};
    return test::counted(std::aligned_alloc(a, (n + a - 1) / a * a));
#endif
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::counted(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

namespace test {

template<class T>
void exercise(ragged::backend mode) {
    using ragged::status;
    constexpr std::size_t width = 37;
    constexpr std::array<ragged::index, 3> lengths{2, 0, 1};
    constexpr std::array<float, 3> scales{1.0f, 2.0f, 3.0f};
    const ragged::options opt{mode, 1.0f, scales};
    std::array<ragged::index, 4> cu{};
    std::array<ragged::index, 3> ids{}, pos{};
    std::array<float, 6 * width> padded{}, restored{};
    std::array<T, 3 * width> packed{}, last{};
    std::array<std::span<const float>, 3> inputs{
        std::span(padded).first(2 * width), {}, std::span(padded).last(width)};
    std::array<std::span<float>, 3> outputs{
        std::span(restored).first(2 * width), {}, std::span(restored).last(width)};
    padded.fill(1.25f);

    const auto before = test::allocations.load();
    for (int i = 0; i < 100; ++i) {
        CHECK(ragged::build_offsets(lengths, cu) == status::ok);
        CHECK(ragged::build_metadata(lengths, cu, ids, pos) == status::ok);
        CHECK(ragged::pack_padded<float, T>(cu, width, 2, padded, packed, opt) == status::ok);
        CHECK(ragged::unpack_padded<T, float>(cu, width, 2, packed, restored, opt) == status::ok);
        CHECK(ragged::pack_scattered<float, T>(cu, width, inputs, packed, opt) == status::ok);
        CHECK(ragged::unpack_scattered<T, float>(cu, width, packed, outputs, opt) == status::ok);
        CHECK(ragged::unpack_last<T, T>(cu, width, packed, last, opt) == status::ok);
        CHECK(ragged::unpack_last<T, float>(cu, width, packed, restored, opt) == status::ok);
    }
    CHECK(test::allocations.load() == before);
}

} // namespace test

int main() {
    test::exercise<ragged::fp8_e4m3>(ragged::backend::automatic);
    for (auto mode : test::engines()) {
        test::exercise<ragged::bf16>(mode);
        test::exercise<ragged::fp8_e4m3>(mode);
    }
}
