#include "select.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(TK64_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tk64 {

bool avx2_available() noexcept {
#if !defined(TK64_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool available = [] {
        int registers[4];
        __cpuid(registers, 0);
        if (registers[0] < 7) return false;
        __cpuidex(registers, 1, 0);
        constexpr int avx_and_osxsave = (1 << 27) | (1 << 28);
        if ((registers[2] & avx_and_osxsave) != avx_and_osxsave ||
            (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(registers, 7, 0);
        return (registers[1] & (1 << 5)) != 0;
    }();
    return available;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

namespace {

detail::Heap select(std::span<const float> input, Selection selection, bool weights) {
    if (input.size() < k || input.size() > UINT32_MAX)
        throw std::invalid_argument("vocabulary size must be in [64, 2^32-1]");
    detail::Heap heap;
    for (std::uint32_t i = 0; i < k; ++i) {
        if (!detail::valid(input[i], weights)) throw std::invalid_argument("invalid score");
        heap.nodes[i] = {input[i], i};
    }
    for (std::size_t i = k / 2; i != 0; --i) heap.sift_down(i - 1, k);
    bool ok;
#ifdef TK64_HAS_AVX2
    if (selection == Selection::automatic && avx2_available())
        ok = detail::scan_avx2(heap, input, weights);
    else
#else
    (void)selection;
#endif
        ok = detail::scan_scalar(heap, input, k, weights);
    if (!ok) throw std::invalid_argument("invalid score");
    heap.sort_descending();
    if (heap.nodes[0].score == (weights ? 0.0f : -detail::infinity))
        throw std::invalid_argument("distribution has no positive mass");
    return heap;
}

// Sum contiguous stretches between retained IDs. Short independent sums keep
// rounding local and preserve the tail even when the head rounds to one.
template<class Mass>
double tail_sum(std::span<const float> input, const Top64& sample, Mass mass) {
    auto ids = sample.ids;
    std::sort(ids.begin(), ids.end());
    double total = 0, correction = 0;
    std::size_t pos = 0;
    for (std::size_t rank = 0; rank <= k; ++rank) {
        const std::size_t end = rank == k ? input.size() : ids[rank];
        while (pos < end) {
            const std::size_t stop = pos + std::min<std::size_t>(end - pos, 128);
            double block = 0;
            for (; pos < stop; ++pos) block += mass(input[pos]);
            const double y = block - correction;
            const double sum = total + y;
            correction = (sum - total) - y;
            total = sum;
        }
        if (rank != k) ++pos;
    }
    return total;
}

template<bool Weights>
Top64 extract(std::span<const float> input, Selection selection) {
    const auto heap = select(input, selection, Weights);
    const double maximum = heap.nodes[0].score;
    Top64 out;
    out.vocab_size = static_cast<std::uint32_t>(input.size());
    double others = 0;
    for (std::size_t i = k; i-- > 0;) {
        const auto [score, id] = heap.nodes[i];
        out.ids[i] = id;
        if constexpr (Weights) {
            out.logits[i] = score == 0 ? -detail::infinity : static_cast<float>(std::log(double(score)));
            if (i != 0) others += score;
        } else {
            out.logits[i] = score;
            if (i != 0) others += std::exp(double(score) - maximum);
        }
    }
    if constexpr (Weights) {
        const double tail = tail_sum(input, out, [](double x) { return x; });
        const double total = maximum + (others + tail);
        out.logsumexp = maximum == 1 ? std::log1p(others + tail) : std::log(total);
        out.p_tail = tail / total;
    } else {
        double tail = tail_sum(input, out, [maximum](double x) { return std::exp(x - maximum); });
        double factor = 1;
        double rest = others + tail;
        // Individual exponentials can underflow even though their sum fits.
        // Only rescan for a tail close to the subnormal range.
        if (tail < 1e-290) {
            const auto scaled = [maximum](double x) { return std::exp((x - maximum) + 512); };
            factor = std::exp(-512.0);
            if (input.size() > k && out.logits.back() != -detail::infinity)
                tail = tail_sum(input, out, scaled);
            if (others < 1e-290) {
                double sum = tail;
                for (std::size_t i = k; --i > 0;) sum += scaled(out.logits[i]);
                rest = sum * factor;
            }
        }
        out.logsumexp = maximum + std::log1p(rest);
        out.p_tail = (tail / (1.0 + rest)) * factor;
    }
    return out;
}

} // namespace

Top64 extract_top64(std::span<const float> logits, Selection selection) {
    return extract<false>(logits, selection);
}

Top64 extract_probabilities(std::span<const float> weights, Selection selection) {
    return extract<true>(weights, selection);
}

std::array<double, k> Top64::probabilities() const noexcept {
    std::array<double, k> p;
    double sum = 0;
    for (std::size_t i = k; i-- > 0;) {
        p[i] = std::exp(double(logits[i]) - logits.front());
        sum += p[i];
    }
    const double scale = (1.0 - p_tail) / sum;
    for (double& x : p) x *= scale;
    return p;
}

std::array<double, k> Top64::log_probabilities() const noexcept {
    std::array<double, k> log_p;
    double others = 0;
    for (std::size_t i = k; i-- > 0;) {
        log_p[i] = double(logits[i]) - logits.front();
        if (i) others += std::exp(log_p[i]);
    }
    const double shift = std::log1p(-p_tail) - std::log1p(others);
    for (double& x : log_p) x += shift;
    return log_p;
}

} // namespace tk64
