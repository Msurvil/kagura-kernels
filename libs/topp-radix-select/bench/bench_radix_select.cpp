// SPDX-License-Identifier: MIT
#include "topp_radix_select.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <vector>

namespace {
using namespace topp_radix_select;

// All benchmark inputs are finite. Rebuild mutable workspaces inside the
// timed region so each call starts with the same read-only logits.
bool higher(token a, token b) {
    return a.value > b.value || (a.value == b.value && a.token_id < b.token_id);
}

template<bool Partial>
cutoff baseline_k(std::span<const float> xs, std::uint32_t k, std::span<token> work) {
    for (std::uint32_t i = 0; i < xs.size(); ++i) {
        work[i] = {i, xs[i]};
    }
    if constexpr (Partial) {
        std::partial_sort(work.begin(), work.begin() + k, work.end(), higher);
    } else {
        std::nth_element(work.begin(), work.begin() + (k - 1), work.end(), higher);
    }
    return {k, work[k - 1]};
}

struct weighted {
    token item;
    double mass;
};

template<bool Partial>
cutoff baseline_p(std::span<const float> xs, double p, std::span<weighted> work) {
    const double maximum = *std::max_element(xs.begin(), xs.end());
    double total = 0;
    for (std::uint32_t i = 0; i < xs.size(); ++i) {
        const double mass = std::exp(static_cast<double>(xs[i]) - maximum);
        work[i] = {{i, xs[i]}, mass};
        total += mass;
    }
    double target = p * total;
    auto first = work.begin();
    auto end = work.end();
    const auto compare = [](const weighted& a, const weighted& b) {
        return higher(a.item, b.item);
    };
    if constexpr (Partial) {
        // Extend the sorted prefix geometrically, without knowing its final size.
        auto length = (end - first) / 8;
        while (first != end) {
            const auto next = work.begin() + length;
            std::partial_sort(first, next, end, compare);
            for (; first != next; ++first) {
                target -= first->mass;
                if (target <= 0) {
                    return {static_cast<std::uint32_t>(first - work.begin() + 1), first->item};
                }
            }
            length = std::min(length * 2, end - work.begin());
        }
        return {};
    } else {
        // Weighted selection by median partition, discarding one half per step.
        while (end - first > 1) {
            const auto mid = first + (end - first) / 2;
            std::nth_element(first, mid, end, compare);
            double left = 0;
            for (auto it = first; it != mid; ++it) {
                left += it->mass;
            }
            if (left >= target) {
                end = mid;
            } else {
                first = mid;
                target -= left;
            }
        }
        return {static_cast<std::uint32_t>(first - work.begin() + 1), first->item};
    }
}

template<class Function>
double median_us(Function run, cutoff expected) {
    using clock = std::chrono::steady_clock;
    std::array<double, 15> times{};
    for (std::size_t i = 0; i <= times.size(); ++i) {
        const auto start = clock::now();
        const auto actual = run();
        const auto stop = clock::now();
        if (actual.count != expected.count || actual.last.token_id != expected.last.token_id ||
            actual.last.value != expected.last.value) {
            std::cerr << "cutoff mismatch at rank " << expected.count << '\n';
            std::exit(1);
        }
        if (i != 0) { // One untimed warmup.
            times[i - 1] = std::chrono::duration<double, std::micro>(stop - start).count();
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void run_size(unsigned n) {
    std::mt19937 rng(2026 + n);
    std::normal_distribution<float> normal(0, 2);
    std::vector<float> logits(n);
    for (float& x : logits) {
        x = normal(rng);
    }
    std::vector<token> scratch(n);
    for (const auto k : {40u, 1024u}) {
        const auto expected = baseline_k<false>(logits, k, scratch);
        const double r8 = median_us([&] { return radix_select_topk<8>(logits, k); }, expected);
        const double r11 = median_us([&] { return radix_select_topk<11>(logits, k); }, expected);
        const double partial = median_us([&] { return baseline_k<true>(logits, k, scratch); }, expected);
        const double nth = median_us([&] { return baseline_k<false>(logits, k, scratch); }, expected);
        std::cout << n << "\tk=" << k << '\t' << r8 << '\t' << r11 << '\t'
                  << partial << '\t' << nth << '\n';
    }
    std::vector<weighted> weights(n);
    constexpr double p = 0.9;
    const auto expected = baseline_p<false>(logits, p, weights);
    const double r = median_us([&] { return radix_select_topp(logits, p); }, expected);
    const double partial = median_us([&] { return baseline_p<true>(logits, p, weights); }, expected);
    const double nth = median_us([&] { return baseline_p<false>(logits, p, weights); }, expected);
    std::cout << n << "\tp=0.9\t" << r << "\t-\t" << partial << '\t' << nth << '\n';
}
} // namespace

int main() {
    std::cout << "Median us/token (15 samples, threshold only)\n"
              << "V\ttask\tradix8\tradix11\tpartial_sort\tnth_element\n"
              << std::fixed << std::setprecision(1);
    for (const auto n : {32768u, 128256u, 256000u}) {
        run_size(n);
    }
}
