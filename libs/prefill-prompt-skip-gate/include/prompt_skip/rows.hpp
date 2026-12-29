#pragma once

#include <cstddef>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace prompt_skip {
namespace detail {

template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) noexcept {
    if (a.empty() || b.empty()) {
        return false;
    }
    const std::less<const void*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

template<class Dense, class Packed>
void check_rows(std::span<const std::size_t> indices, std::size_t width,
                std::span<Dense> dense, std::span<Packed> packed) {
    if (width == 0 || dense.size() % width != 0 || packed.size() % width != 0 ||
        packed.size() / width != indices.size()) {
        throw std::invalid_argument("invalid row dimensions");
    }
    if (overlaps(dense, packed) || overlaps(indices, dense) || overlaps(indices, packed)) {
        throw std::invalid_argument("row buffers and indices must be disjoint");
    }
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= dense.size() / width || (i && indices[i - 1] >= indices[i])) {
            throw std::invalid_argument("expected increasing in-range row indices");
        }
    }
}

} // namespace detail

template<class T>
    requires std::is_trivially_copyable_v<T>
void compact_rows(std::span<const std::size_t> indices, std::size_t width,
                  std::span<const T> dense, std::span<T> packed) {
    detail::check_rows(indices, width, dense, packed);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(packed.data() + i * width, dense.data() + indices[i] * width,
                    width * sizeof(T));
    }
}

// Start with the original dense rows. Only selected rows are overwritten.
template<class T>
    requires std::is_trivially_copyable_v<T>
void scatter_rows(std::span<const std::size_t> indices, std::size_t width,
                  std::span<const T> packed, std::span<T> dense) {
    detail::check_rows(indices, width, dense, packed);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(dense.data() + indices[i] * width, packed.data() + i * width,
                    width * sizeof(T));
    }
}

} // namespace prompt_skip
