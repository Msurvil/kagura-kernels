#include "simd_cosine.hpp"

#include <cstdlib>
#include <initializer_list>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace simd_cosine;
    constexpr std::size_t n = 31, q = 5, d = 129, k = 10;
    float data[(n + q) * d]{}, scales[n + q]{};
    std::int8_t codes[(n + q) * d]{};
    Neighbor results[q * k]{};
    for (std::size_t i = 0; i < n + q; ++i) data[i * d] = 1.0f;

    for (Backend mode : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        const auto before = allocations;
        l2_normalize_rows_f32(data, n + q, d, mode);
        quantize_embeddings_i8(data, n + q, d, codes, scales, mode);
        if (topk_cosine_search_f32(data, data + n * d, n, q, d, k, results, mode) != k ||
            topk_cosine_search_i8(codes, scales, codes + n * d, scales + n,
                                   n, q, d, k, results, mode) != k ||
            allocations != before) return EXIT_FAILURE;
    }
}
