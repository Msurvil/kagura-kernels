#pragma once

#include "tk64/top64.hpp"

#include <limits>
#include <utility>

namespace tk64::detail {

inline constexpr float infinity = std::numeric_limits<float>::infinity();

struct Entry {
    float score;
    std::uint32_t id;
};

inline bool better(Entry a, Entry b) noexcept {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// The weakest retained entry is at the root. New IDs always arrive in order.
struct Heap {
    std::array<Entry, k> nodes;

    void sift_down(std::size_t i, std::size_t end) noexcept {
        const Entry x = nodes[i];
        while (2 * i + 1 < end) {
            std::size_t child = 2 * i + 1;
            if (child + 1 < end && better(nodes[child], nodes[child + 1])) ++child;
            if (!better(x, nodes[child])) break;
            nodes[i] = nodes[child];
            i = child;
        }
        nodes[i] = x;
    }

    void offer(float score, std::size_t id) noexcept {
        if (score > nodes[0].score) {
            nodes[0] = {score, static_cast<std::uint32_t>(id)};
            sift_down(0, k);
        }
    }

    void sort_descending() noexcept {
        for (std::size_t end = k - 1; end != 0; --end) {
            std::swap(nodes[0], nodes[end]);
            sift_down(0, end);
        }
    }
};

inline bool valid(float x, bool weights) noexcept {
    return x < infinity && (!weights || x >= 0);
}

inline bool scan_scalar(Heap& heap, std::span<const float> input, std::size_t i,
                        bool weights) noexcept {
    for (; i < input.size(); ++i) {
        if (!valid(input[i], weights)) return false;
        heap.offer(input[i], i);
    }
    return true;
}

#ifdef TK64_HAS_AVX2
bool scan_avx2(Heap& heap, std::span<const float> input, bool weights) noexcept;
#endif

} // namespace tk64::detail
