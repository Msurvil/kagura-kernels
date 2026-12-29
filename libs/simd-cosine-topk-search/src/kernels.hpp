#pragma once

#include "simd_cosine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace simd_cosine::detail {

template <class T>
using Search = std::size_t (*)(const T*, const float*, const T*, const float*,
                               std::size_t, std::size_t, std::size_t, std::size_t,
                               Neighbor*) noexcept;

struct Kernels {
    void (*normalize)(float*, std::size_t, std::size_t) noexcept;
    void (*quantize)(const float*, std::size_t, std::size_t, std::int8_t*, float*) noexcept;
    Search<float> search_f32;
    Search<std::int8_t> search_i8;
};

extern const Kernels scalar;
#if defined(SIMD_COSINE_HAS_AVX2)
extern const Kernels avx2;
#endif

namespace {

inline std::int8_t quantize_one(float x, float scale) noexcept {
    const float code = std::nearbyint(x / scale);
    return static_cast<std::int8_t>(std::clamp(code, -127.0f, 127.0f));
}

template <class Ops>
void normalize(float* data, std::size_t rows, std::size_t d) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = data + r * d;
        double squared;
        Ops::template dot<1>(row, row, d, &squared);
        if (squared > 0.0) {
            Ops::scale(row, d, 1.0 / std::sqrt(squared));
        }
    }
}

template <class Ops>
void quantize(const float* data, std::size_t rows, std::size_t d, std::int8_t* codes,
              float* scales) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = data + r * d;
        auto* dest = codes + r * d;
        const float peak = Ops::absmax(row, d);
        if (peak == 0.0f) {
            scales[r] = 0.0f;
            std::fill_n(dest, d, std::int8_t{0});
        } else {
            scales[r] = std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
            Ops::encode(row, d, scales[r], dest);
        }
    }
}

inline bool better(Neighbor a, Neighbor b) noexcept {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// With "better" as the comparator the worst retained neighbor is at the root.
inline void offer(Neighbor* heap, std::size_t k, Neighbor candidate) noexcept {
    if (candidate.id < k) {
        heap[candidate.id] = candidate;
        std::push_heap(heap, heap + candidate.id + 1, better);
    } else if (better(candidate, heap[0])) {
        std::pop_heap(heap, heap + k, better);
        heap[k - 1] = candidate;
        std::push_heap(heap, heap + k, better);
    }
}

template <class Ops, class T, std::size_t Count>
void scan_tile(const T* db, const float* db_scales, const T* queries,
               const float* query_scales, std::size_t first, std::size_t n,
               std::size_t d, std::size_t k, Neighbor* results) noexcept {
    using Sum = std::conditional_t<std::is_same_v<T, float>, double, std::int64_t>;
    for (std::size_t id = 0; id < n; ++id) {
        Sum sums[Count];
        Ops::template dot<Count>(db + id * d, queries + first * d, d, sums);
        for (std::size_t j = 0; j < Count; ++j) {
            double score = static_cast<double>(sums[j]);
            if constexpr (std::is_same_v<T, std::int8_t>) {
                score *= static_cast<double>(db_scales[id]) * query_scales[first + j];
            }
            offer(results + (first + j) * k, k, {id, static_cast<float>(score)});
        }
    }
    for (std::size_t j = 0; j < Count; ++j) {
        auto* heap = results + (first + j) * k;
        std::sort_heap(heap, heap + k, better);
    }
}

template <class Ops, class T>
std::size_t search(const T* db, const float* db_scales, const T* queries,
                   const float* query_scales, std::size_t n, std::size_t q,
                   std::size_t d, std::size_t k, Neighbor* results) noexcept {
    k = std::min(k, n);
    if (!k || !d || !q) {
        return 0;
    }
    std::size_t first = 0;
    for (; q - first >= 4; first += 4) {
        scan_tile<Ops, T, 4>(db, db_scales, queries, query_scales, first, n, d, k, results);
    }
    switch (q - first) {
    case 3:
        scan_tile<Ops, T, 3>(db, db_scales, queries, query_scales, first, n, d, k, results);
        break;
    case 2:
        scan_tile<Ops, T, 2>(db, db_scales, queries, query_scales, first, n, d, k, results);
        break;
    case 1:
        scan_tile<Ops, T, 1>(db, db_scales, queries, query_scales, first, n, d, k, results);
        break;
    }
    return k;
}

template <class Ops>
constexpr Kernels make_kernels() noexcept {
    return {normalize<Ops>, quantize<Ops>, search<Ops, float>, search<Ops, std::int8_t>};
}

} // namespace
} // namespace simd_cosine::detail
