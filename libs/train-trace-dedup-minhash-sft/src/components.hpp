#pragma once

#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace trace_dedup::detail {

class Components {
    std::vector<std::size_t> parent_;
    std::vector<std::size_t> size_;

public:
    explicit Components(std::size_t count) : parent_(count), size_(count, 1) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    std::size_t find(std::size_t i) noexcept {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }

    void join(std::size_t a, std::size_t b) noexcept {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (size_[a] < size_[b]) std::swap(a, b);
        parent_[b] = a;
        size_[a] += size_[b];
    }
};

} // namespace trace_dedup::detail
