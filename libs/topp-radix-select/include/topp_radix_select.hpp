// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace topp_radix_select {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

// The raw transform preserves all 32 bits, including NaN signs and payloads.
[[nodiscard]] constexpr std::uint32_t float_to_sortable_u32(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    // XOR with all ones for negative values and just the sign bit otherwise.
    return bits ^ ((0u - (bits >> 31)) | 0x80000000u);
}

struct token {
    std::uint32_t token_id{};
    float value{};
};

namespace detail {

// NaNs share the lowest rank. Every non-NaN has a nonzero sortable key.
constexpr std::uint32_t key(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto valid = static_cast<std::uint32_t>((bits & 0x7fffffffu) <= 0x7f800000u);
    return float_to_sortable_u32(value) & (0u - valid);
}

constexpr auto neg_inf = key(-std::numeric_limits<float>::infinity());
constexpr auto pos_inf = key(std::numeric_limits<float>::infinity());

} // namespace detail

// The last retained token in descending rank order. count == 0 means empty.
struct cutoff {
    std::uint32_t count{};
    token last{};

    [[nodiscard]] constexpr bool contains(std::uint32_t id, float value) const noexcept {
        const auto a = detail::key(value);
        const auto b = detail::key(last.value);
        return count != 0 && (a > b || (a == b && id <= last.token_id));
    }
};

// Pass the original logits and disjoint output storage. Writes in token ID order.
// Insufficient capacity leaves the output untouched.
[[nodiscard]] inline std::size_t copy_selected(std::span<const float> logits,
                                               cutoff selection,
                                               std::span<token> output) noexcept {
    if (selection.count == 0 || output.size() < selection.count || logits.size() > UINT32_MAX) {
        return 0;
    }
    std::size_t written = 0;
    for (std::uint32_t i = 0; i < logits.size() && written < selection.count; ++i) {
        if (selection.contains(i, logits[i])) {
            output[written++] = {i, logits[i]};
        }
    }
    return written;
}

// Select the kth largest logit, breaking ties by smaller token ID. k is one-based
// and saturates at the vocabulary size. Token IDs and counts must fit in 32 bits.
template<unsigned Bits = 11>
[[nodiscard]] inline cutoff radix_select_topk(std::span<const float> logits,
                                              std::size_t k) noexcept {
    static_assert(Bits == 8 || Bits == 11);
    if (k == 0 || logits.empty() || logits.size() > UINT32_MAX) {
        return {};
    }
    const auto n = static_cast<std::uint32_t>(logits.size());
    const auto count = static_cast<std::uint32_t>(std::min(k, logits.size()));
    if (count == 1) {
        std::uint32_t best = 0;
        for (std::uint32_t i = 1; i < n; ++i) {
            if (detail::key(logits[i]) > detail::key(logits[best])) {
                best = i;
            }
        }
        return {1, {best, logits[best]}};
    }

    std::array<std::uint32_t, 1u << Bits> histogram;
    std::uint32_t rank = count;
    std::uint32_t prefix = 0;
    std::uint32_t mask = 0;
    for (unsigned remaining = 32; remaining != 0;) {
        const unsigned width = std::min(remaining, Bits);
        remaining -= width;
        const unsigned bins = 1u << width;
        std::fill_n(histogram.begin(), bins, 0u);
        for (float x : logits) {
            const auto key = detail::key(x);
            if ((key & mask) == prefix) {
                ++histogram[(key >> remaining) & (bins - 1)];
            }
        }
        // rank is one-based within the current prefix. Skip whole higher bins.
        unsigned digit = bins - 1;
        while (rank > histogram[digit]) {
            rank -= histogram[digit--];
        }
        prefix |= digit << remaining;
        mask |= (bins - 1) << remaining;
        if (histogram[digit] == 1) {
            break;
        }
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        if ((detail::key(logits[i]) & mask) == prefix && --rank == 0) {
            return {count, {i, logits[i]}};
        }
    }
    return {};
}

// The output span's length specifies k. The returned cutoff describes the
// written prefix of output. The input and output must be disjoint.
template<unsigned Bits = 11>
[[nodiscard]] inline cutoff radix_select_topk(std::span<const float> logits,
                                              std::span<token> output) noexcept {
    const auto result = radix_select_topk<Bits>(logits, output.size());
    (void)copy_selected(logits, result, output);
    return result;
}

namespace detail {

// Exact nonnegative sum in units of 2^-1074. At most UINT32_MAX weights in
// [0,1] need 1074 + 32 bits. This makes prefix comparisons independent of the
// order of accumulation and of the partition into histogram bins.
class weight_sum {
    std::array<std::uint64_t, 18> words_{};

    void add_word(unsigned i, std::uint64_t x) noexcept {
        words_[i] += x;
        while (words_[i] < x) {
            x = 1;
            ++words_[++i];
        }
    }

public:
    void add(double x) noexcept {
        const auto bits = std::bit_cast<std::uint64_t>(x);
        constexpr auto hidden = std::uint64_t{1} << 52;
        const auto exponent = static_cast<unsigned>(bits >> 52);
        const auto significand = (bits & (hidden - 1)) | (exponent ? hidden : 0);
        const unsigned offset = exponent ? exponent - 1 : 0;
        const unsigned i = offset / 64;
        const unsigned shift = offset % 64;
        add_word(i, significand << shift);
        if (shift > 11) {
            add_word(i + 1, significand >> (64 - shift));
        }
    }

    void merge(const weight_sum& other) noexcept {
        for (unsigned i = 0; i < words_.size(); ++i) {
            add_word(i, other.words_[i]);
        }
    }

    // Keep the leading 53 bits plus a guard bit. On a halfway case, check
    // all discarded bits before rounding to nearest, ties to even.
    [[nodiscard]] double rounded() const noexcept {
        unsigned hi = static_cast<unsigned>(words_.size() - 1);
        while (hi && !words_[hi]) {
            --hi;
        }
        if (hi == 0 && words_[0] < (std::uint64_t{1} << 53)) {
            return std::bit_cast<double>(words_[0]);
        }
        const unsigned top = hi * 64 + 63 - static_cast<unsigned>(std::countl_zero(words_[hi]));
        const unsigned i = (top - 53) / 64;
        const unsigned shift = (top - 53) % 64;
        auto head = words_[i] >> shift;
        if (shift && i < hi) {
            head |= words_[hi] << (64 - shift);
        }
        // The leading bit supplies one unit of the biased exponent.
        auto bits = (static_cast<std::uint64_t>(top - 52) << 52) + (head >> 1);
        if (head & 1) {
            bool up = (head & 2) || (words_[i] & ((std::uint64_t{1} << shift) - 1));
            for (unsigned j = 0; !up && j < i; ++j) {
                up = words_[j] != 0;
            }
            bits += up;
        }
        return std::bit_cast<double>(bits);
    }
};

struct mass_bin {
    weight_sum mass;
    std::uint32_t count{};
    std::uint32_t last_id{};
    std::uint32_t lowest{UINT32_MAX};
    std::uint32_t highest{};

    void add(std::uint32_t id, std::uint32_t k, double weight) noexcept {
        mass.add(weight);
        ++count;
        last_id = id;
        lowest = std::min(lowest, k);
        highest = std::max(highest, k);
    }
};

// For p == 1 retain the entire unmasked support, including underflowed tails.
// If a positive infinity is present, only positive infinities have mass.
inline cutoff full_support(std::span<const float> logits) noexcept {
    cutoff result{};
    std::uint32_t lowest = pos_inf;
    bool infinite = false;
    for (std::uint32_t i = 0; i < logits.size(); ++i) {
        const auto k = key(logits[i]);
        if (k == pos_inf && !infinite) {
            infinite = true;
            result = {};
            lowest = pos_inf;
        }
        if (k > neg_inf && (!infinite || k == pos_inf)) {
            ++result.count;
            if (k <= lowest) {
                lowest = k;
                result.last = {i, logits[i]};
            }
        }
    }
    return result;
}

} // namespace detail

// Smallest descending prefix whose rounded softmax mass reaches p * total.
// NaNs and -infinity are masked. Positive infinities split all mass equally.
[[nodiscard]] inline cutoff radix_select_topp(std::span<const float> logits,
                                              double p) noexcept {
    if (!(p > 0) || logits.empty() || logits.size() > UINT32_MAX) {
        return {};
    }
    if (p >= 1) {
        return detail::full_support(logits);
    }
    std::uint32_t maximum = 0;
    for (float x : logits) {
        maximum = std::max(maximum, detail::key(x));
    }
    if (maximum <= detail::neg_inf) {
        return {};
    }
    if (maximum == detail::pos_inf) {
        const auto support = detail::full_support(logits);
        return radix_select_topk(logits, static_cast<std::size_t>(std::ceil(p * support.count)));
    }
    const double max_logit = std::bit_cast<float>(
        (maximum >> 31) ? (maximum ^ 0x80000000u) : ~maximum);

    // Coarse buckets cover steps of 1/8 in the softmax exponent. The last
    // interval includes the entire tail, which can still win for p near 1.
    std::array<detail::mass_bin, 256> bins{};
    for (std::uint32_t i = 0; i < logits.size(); ++i) {
        const auto key = detail::key(logits[i]);
        if (key > detail::neg_inf) {
            const double gap = max_logit - static_cast<double>(logits[i]);
            const auto bucket = static_cast<unsigned>(std::min(255.0, gap * 8));
            bins[255 - bucket].add(i, key, std::exp(-gap));
        }
    }
    detail::weight_sum total;
    for (const auto& bin : bins) {
        if (bin.count) {
            total.merge(bin.mass);
        }
    }
    const double target = p * total.rounded();
    detail::weight_sum before;
    std::uint32_t retained = 0;
    for (;;) {
        // before and retained describe all tokens strictly above this bin.
        unsigned digit = 255;
        for (; digit > 0; --digit) {
            const auto& bin = bins[digit];
            if (bin.count) {
                auto through = before;
                through.merge(bin.mass);
                if (through.rounded() >= target) {
                    break;
                }
                retained += bin.count;
                before = through;
            }
        }
        const auto& hit = bins[digit];
        if (hit.count == 1) {
            return {retained + 1, {hit.last_id, logits[hit.last_id]}};
        }
        const auto low = hit.lowest;
        const auto range = hit.highest - low;
        if (!range) {
            // Consume equal logits in ID order, evaluating their weight once.
            const double weight = std::exp(static_cast<double>(logits[hit.last_id]) - max_logit);
            for (std::uint32_t i = 0; i < logits.size(); ++i) {
                if (detail::key(logits[i]) == low) {
                    before.add(weight);
                    ++retained;
                    if (before.rounded() >= target) {
                        return {retained, {i, logits[i]}};
                    }
                }
            }
            return {};
        }
        // Subtract the lowest key to skip common leading bits even when the
        // interval straddles a power of two. Each pass removes up to 8 bits.
        const auto width = static_cast<unsigned>(std::bit_width(range));
        const unsigned shift = width > 8 ? width - 8 : 0;
        bins.fill({});
        for (std::uint32_t i = 0; i < logits.size(); ++i) {
            const auto key = detail::key(logits[i]);
            const auto offset = key - low;
            if (offset <= range) {
                const double w = std::exp(static_cast<double>(logits[i]) - max_logit);
                bins[offset >> shift].add(i, key, w);
            }
        }
    }

}

} // namespace topp_radix_select
