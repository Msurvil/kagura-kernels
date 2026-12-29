#include "check.hpp"
#include "kvcal/calibration.hpp"
#include <array>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++test::allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(n ? n : 1, a)) return p;
#else
    if (void* p = std::aligned_alloc(a, n ? (n + a - 1) / a * a : a)) return p;
#endif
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
    using kvcal::Format;
    std::array<float, 102> input{}, output{};
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i) - 45;
    std::array<std::uint8_t, 102> bytes{};
    std::array<kvcal::Scale, 18> scales{};
    std::array<kvcal::Statistics, 18> stats{};
    std::array<float, 7> scratch{};
    for (const auto f : {Format::i8_symmetric, Format::i8_asymmetric, Format::u4_symmetric,
                         Format::u4_asymmetric, Format::e4m3}) {
        const kvcal::Spec s{0, 2, 17, 7, f};
        const auto buffer = std::span(bytes).first(3 * s.bytes_per_token());
        const auto table = kvcal::calibrate(s, input);
        const auto before = test::allocations;
        for (int i = 0; i < 32; ++i) {
            kvcal::quantize(s, input, table.scales, buffer);
            kvcal::dequantize(s, buffer, table.scales, output);
            kvcal::calibrate_tokens(s, input, scales, kvcal::Method::p999, {}, stats, scratch);
            kvcal::quantize(s, input, scales, buffer);
            kvcal::dequantize(s, buffer, scales, output);
        }
        CHECK(test::allocations == before);
        CHECK(output[0] < 0 && output.back() > 0);
    }
}
