#include "detail.hpp"

#include <limits>
#include <stdexcept>

#if defined(ROPE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace rope {
namespace {

#if defined(ROPE_HAS_AVX2)
bool detect_avx2() noexcept {
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

template<class A, class B>
bool overlaps(std::span<A> left, std::span<B> right) {
    if (left.empty() || right.empty()) {
        return false;
    }
    const auto a = reinterpret_cast<std::uintptr_t>(left.data());
    const auto b = reinterpret_cast<std::uintptr_t>(right.data());
    return a <= b ? b - a < left.size_bytes() : a - b < right.size_bytes();
}

template<class T>
void validate(const Cache& cache, const Batch& batch, std::span<const T> src, std::span<T> dst) {
    if (batch.layout != Layout::interleaved && batch.layout != Layout::half_split) {
        throw std::invalid_argument("invalid layout");
    }
    const auto dim = cache.config().head_dim;
    const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
    if (!batch.num_heads || batch.num_heads > limit / dim ||
        batch.tokens > limit / (dim * batch.num_heads)) {
        throw std::invalid_argument("invalid or overflowing batch shape");
    }
    const auto count = batch.tokens * batch.num_heads * dim;
    if (src.size() != count || dst.size() != count) {
        throw std::invalid_argument("span length does not match batch shape");
    }
    if ((src.data() != dst.data() && overlaps(src, dst)) || overlaps(batch.position_ids, dst)) {
        throw std::invalid_argument("unsafe overlap with destination");
    }

    const auto capacity = cache.config().target_ctx;
    if (batch.position_ids.empty()) {
        if (batch.first_position > capacity || batch.tokens > capacity - batch.first_position) {
            throw std::out_of_range("contiguous positions exceed cache");
        }
    } else {
        if (batch.first_position || batch.position_ids.size() != batch.tokens) {
            throw std::invalid_argument("expected zero offset and one ID per token");
        }
        for (auto id : batch.position_ids) {
            if (id >= capacity) {
                throw std::out_of_range("position ID exceeds cache");
            }
        }
    }
}

template<class T>
void dispatch(const Cache& cache, const Batch& batch, std::span<const T> src, std::span<T> dst,
              Backend backend) {
    validate(cache, batch, src, dst);
    if (backend != Backend::automatic && backend != Backend::scalar && backend != Backend::avx2) {
        throw std::invalid_argument("invalid backend");
    }
#if defined(ROPE_HAS_AVX2)
    if (avx2_available()) {
        // Scalar also gets hardware FMA on eligible hosts, one pair at a time.
        detail::native_rotate(cache, batch, src.data(), dst.data(), backend != Backend::scalar);
        return;
    }
#endif
    if (backend == Backend::avx2) {
        throw std::runtime_error("AVX2/FMA unavailable");
    }
    if (batch.layout == Layout::half_split) {
        detail::for_heads(cache, batch, src.data(), dst.data(), [](const T* x, T* y, Row row) {
            detail::scalar_pairs<true>(x, y, row, 0);
        });
    } else {
        detail::for_heads(cache, batch, src.data(), dst.data(), [](const T* x, T* y, Row row) {
            detail::scalar_pairs<false>(x, y, row, 0);
        });
    }
}

} // namespace

bool avx2_available() noexcept {
#if defined(ROPE_HAS_AVX2)
    static const bool available = detect_avx2();
    return available;
#else
    return false;
#endif
}

void rotate(const Cache& cache, const Batch& batch, std::span<const float> src,
            std::span<float> dst, Backend backend) {
    dispatch(cache, batch, src, dst, backend);
}

void rotate(const Cache& cache, const Batch& batch, std::span<const BFloat16> src,
            std::span<BFloat16> dst, Backend backend) {
    dispatch(cache, batch, src, dst, backend);
}

void rotate_reference(const Cache& cache, const Batch& batch, std::span<const double> src,
                      std::span<double> dst) {
    validate(cache, batch, src, dst);
    const auto frequencies = cache.frequencies();
    const auto dim = cache.config().head_dim;
    const bool split = batch.layout == Layout::half_split;
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        const auto p = static_cast<double>(detail::position(batch, t));
        for (std::size_t i = 0; i < frequencies.size(); ++i) {
            const double c = cache.amplitude() * std::cos(p * frequencies[i]);
            const double s = cache.amplitude() * std::sin(p * frequencies[i]);
            const auto a = split ? i : 2 * i;
            const auto b = split ? i + frequencies.size() : a + 1;
            for (std::size_t h = 0; h < batch.num_heads; ++h) {
                const auto offset = (t * batch.num_heads + h) * dim;
                const double x = src[offset + a];
                const double y = src[offset + b];
                dst[offset + a] = std::fma(x, c, -(y * s));
                dst[offset + b] = std::fma(y, c, x * s);
            }
        }
    }
}

} // namespace rope
