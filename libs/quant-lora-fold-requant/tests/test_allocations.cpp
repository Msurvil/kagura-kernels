#include "support.hpp"

#include <new>

namespace {
std::size_t allocations = 0;
bool counting = false;
}

void* operator new(std::size_t n) {
    if (counting) ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    constexpr std::size_t rows = 67, cols = 43, height = 3;
    const auto w = test::random_values(rows * cols, 31);
    const auto a = test::random_values(7 * cols, 77);
    const auto b = test::random_values(rows * 7, 88);
    const std::array adapters{qlfr::Adapter{7, 2, b, a}, qlfr::Adapter{7, -1, b, a}};
    constexpr std::size_t n = height * cols;
    test::Floats guard(n + 2, 121);
    auto scratch = std::span(guard).subspan(1, n);
    for (auto f : test::formats) {
        const auto data = test::encode(rows, cols, f, w);
        test::Bytes out(data.size());
        const qlfr::Matrix m{rows, cols, f, data};
        counting = true;
        const auto dry = qlfr::estimate(m, adapters, f, scratch, {height});
        const auto result = qlfr::fold(m, adapters, {f, out}, scratch, {height});
        counting = false;
        CHECK(allocations == 0 && dry && result);
        CHECK(guard.front() == 121 && guard.back() == 121);
        CHECK(result.metrics.peak_scratch_bytes == n * sizeof(float) + 128 + 34 +
              (f == qlfr::Format::q8_0 ? 0 : 32));
        CHECK(qlfr::scratch_elements(100000, cols, height) == n);

        // Even an oversized tile must not require a dense FP32 matrix.
        const auto direct_count = qlfr::scratch_elements(rows, cols, rows);
        CHECK(direct_count == qlfr::block_size);
        auto inplace = data;
        const qlfr::Matrix direct_base{rows, cols, f, inplace};
        counting = true;
        const auto direct = qlfr::fold(direct_base, adapters, {f, inplace},
                                       scratch.first(direct_count), {rows});
        counting = false;
        CHECK(allocations == 0 && direct && inplace == out);
        CHECK(test::same_metrics(result.metrics, direct.metrics));
        CHECK(direct.metrics.peak_scratch_bytes < result.metrics.peak_scratch_bytes);
    }
}
