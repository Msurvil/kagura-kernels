#include "prefill/selector.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#if PREFILL_HAS_AVX2 && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace prefill {
namespace {

using detail::width;

bool detect_avx2() noexcept {
#if !PREFILL_HAS_AVX2
    return false;
#elif defined(_MSC_VER)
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

Backend resolve(Backend backend) {
    switch (backend) {
    case Backend::automatic:
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::scalar:
        return backend;
    case Backend::avx2:
        if (avx2_available()) {
            return backend;
        }
        throw std::invalid_argument("AVX2 and FMA are unavailable");
    }
    throw std::invalid_argument("invalid backend");
}

void validate(std::span<const float> data, std::size_t dimensions) {
    if (data.size() != dimensions) {
        throw std::invalid_argument("wrong vector dimension");
    }
    for (const float value : data) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("expected finite coordinates");
        }
    }
}

void validate_score(Score score) {
    if (score != Score::upper && score != Score::centroid) {
        throw std::invalid_argument("invalid score");
    }
}

// Set the direction once for a whole scan. The kernels are compiled with
// dynamic rounding enabled, separately from the baseline dispatch code.
class ScopedRounding {
public:
    explicit ScopedRounding(int mode) : previous_(std::fegetround()), changed_(previous_ != mode) {
        if (previous_ < 0 || (changed_ && std::fesetround(mode) != 0)) {
            throw std::runtime_error("floating-point rounding mode unavailable");
        }
    }

    ~ScopedRounding() {
        if (changed_) {
            std::fesetround(previous_);
        }
    }

private:
    int previous_;
    bool changed_;
};

std::size_t offset(std::size_t block, std::size_t dimensions) noexcept {
    return (block / width) * width * dimensions + block % width;
}

} // namespace

bool avx2_available() noexcept {
    static const bool supported = detect_avx2();
    return supported;
}

Selector::Selector(std::size_t dimensions, std::size_t block_size, std::size_t max_tokens)
    : dimensions_(dimensions), block_size_(block_size), max_tokens_(max_tokens) {
    if (dimensions == 0 || block_size == 0) {
        throw std::invalid_argument("dimensions and block size must be positive");
    }
    const std::size_t blocks = max_tokens / block_size;
    const std::size_t tiles = blocks / width + (blocks % width != 0);
    if (tiles > mean_.max_size() / width / dimensions) {
        throw std::length_error("block descriptors too large");
    }
    const std::size_t elements = tiles * width * dimensions;
    sum_.resize(dimensions);
    pending_min_.resize(dimensions);
    pending_max_.resize(dimensions);
    mean_.resize(elements);
    min_.resize(elements);
    max_.resize(elements);
    max_norm_.resize(blocks);
    scores_.resize(blocks);
    ids_.resize(blocks);
}

void Selector::append(std::span<const float> key) {
    if (tokens_ == max_tokens_) {
        throw std::length_error("token capacity exceeded");
    }
    validate(key, dimensions_);
    const ScopedRounding rounding(FE_TONEAREST);
    const bool initial = tokens_ % block_size_ == 0;
    double squared_norm = 0;
    for (std::size_t d = 0; d < dimensions_; ++d) {
        const float value = key[d];
        const double v = value;
        squared_norm += v * v;
        if (initial) {
            sum_[d] = v;
            pending_min_[d] = value;
            pending_max_[d] = value;
        } else {
            sum_[d] += v;
            pending_min_[d] = std::min(pending_min_[d], value);
            pending_max_[d] = std::max(pending_max_[d], value);
        }
    }
    max_squared_norm_ = initial ? squared_norm : std::max(max_squared_norm_, squared_norm);
    ++tokens_;
    if (tokens_ % block_size_ == 0) {
        const auto block = block_count() - 1;
        const auto base = offset(block, dimensions_);
        for (std::size_t d = 0; d < dimensions_; ++d) {
            const auto i = base + d * width;
            mean_[i] = static_cast<float>(sum_[d] / static_cast<double>(block_size_));
            min_[i] = pending_min_[d];
            max_[i] = pending_max_[d];
        }
        max_norm_[block] = std::sqrt(max_squared_norm_);
    }
}

BlockSummary Selector::summary(std::size_t block_id) const {
    if (block_id >= block_count()) {
        throw std::out_of_range("block is not complete");
    }
    BlockSummary result;
    result.k_mean.resize(dimensions_);
    result.k_min.resize(dimensions_);
    result.k_max.resize(dimensions_);
    const auto base = offset(block_id, dimensions_);
    for (std::size_t d = 0; d < dimensions_; ++d) {
        const auto i = base + d * width;
        result.k_mean[d] = mean_[i];
        result.k_min[d] = min_[i];
        result.k_max[d] = max_[i];
    }
    result.max_norm = max_norm_[block_id];
    return result;
}

template<class T>
void Selector::score_range(std::span<const float> query, std::size_t first, std::span<T> out,
                           Score score, Backend backend) const {
    detail::TileKernel<T> kernel = detail::scalar_tile<T>;
#if PREFILL_HAS_AVX2
    if (backend == Backend::avx2) {
        kernel = detail::avx2_tile<T>;
    }
#else
    (void)backend;
#endif
    const ScopedRounding rounding(score == Score::upper ? FE_UPWARD : FE_TONEAREST);
    while (!out.empty()) {
        const auto skip = first % width;
        const auto base = (first - skip) * dimensions_;
        const auto count = std::min(width - skip, out.size());
        const auto* values = (score == Score::upper ? max_ : mean_).data() + base;
        const auto* minima = score == Score::upper ? min_.data() + base : nullptr;
        if (count == width) {
            kernel(query, values, minima, out.data());
        } else {
            std::array<T, width> tile;
            kernel(query, values, minima, tile.data());
            std::copy_n(tile.data() + skip, count, out.data());
        }
        first += count;
        out = out.subspan(count);
    }
}

void Selector::score_blocks(std::span<const float> query, std::span<double> out,
                            Score score, Backend backend) const {
    validate(query, dimensions_);
    validate_score(score);
    if (out.size() < block_count()) {
        throw std::invalid_argument("insufficient score storage");
    }
    score_range(query, 0, out.first(block_count()), score, resolve(backend));
}

void Selector::score_blocks(std::span<const float> query, std::span<float> out,
                            Score score, Backend backend) const {
    validate(query, dimensions_);
    validate_score(score);
    if (out.size() < block_count()) {
        throw std::invalid_argument("insufficient score storage");
    }
    out = out.first(block_count());
    const std::less<const float*> before;
    if (!out.empty() && before(query.data(), out.data() + out.size()) &&
        before(out.data(), query.data() + query.size())) {
        throw std::invalid_argument("query and scores overlap");
    }
    score_range(query, 0, out, score, resolve(backend));
}

std::span<const std::size_t> Selector::select_blocks(
    std::size_t query_pos, std::span<const float> query, std::size_t top_k_global,
    std::size_t sink_blocks, std::size_t local_window_blocks, Score score, Backend backend) {
    validate(query, dimensions_);
    validate_score(score);
    backend = resolve(backend);
    const auto end = std::min(block_count(), query_pos / block_size_);
    const auto first = std::min(end, sink_blocks);
    const auto last = std::max(first, end - std::min(end, local_window_blocks));
    const auto k = std::min(last - first, top_k_global);
    auto ids = std::span(ids_).first(first + k + (end - last));
    if (ids.empty()) {
        return ids;
    }

    // The output itself holds a heap with the worst retained candidate on top.
    std::iota(ids.begin(), ids.begin() + first + k, std::size_t{0});
    if (k != 0 && first + k < last) {
        score_range(query, first, std::span(scores_).subspan(first, last - first), score, backend);
        const auto better = [this](std::size_t a, std::size_t b) {
            return scores_[a] == scores_[b] ? a < b : scores_[a] > scores_[b];
        };
        auto heap = ids.subspan(first, k);
        std::make_heap(heap.begin(), heap.end(), better);
        for (auto id = first + k; id < last; ++id) {
            if (better(id, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = id;
                std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        std::make_heap(heap.begin(), heap.end());
        std::sort_heap(heap.begin(), heap.end());
    }
    std::iota(ids.begin() + first + k, ids.end(), last);
    return ids;
}

} // namespace prefill
