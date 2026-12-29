#pragma once

#include <swiglu_q8/swiglu_q8.hpp>

#include <functional>

namespace swiglu_q8::detail {

template<class T, class U>
inline bool overlaps(std::span<T> a, std::span<U> b) noexcept {
    const std::less<const void*> before;
    return before(a.data(), b.data() + b.size()) &&
           before(b.data(), a.data() + a.size());
}

inline bool valid(Batch batch, std::span<Block> output, Precision precision,
                  const std::span<float>* scratch = nullptr) noexcept {
    if ((precision != Precision::fp32 && precision != Precision::bf16) ||
        batch.rows == 0 || batch.rows > max_rows ||
        batch.width == 0 || batch.width % block_size != 0 ||
        batch.width > batch.gate.size() / batch.rows ||
        batch.width > batch.up.size() / batch.rows) {
        return false;
    }
    const auto count = batch.rows * batch.width;
    if (output.size() < count / block_size) {
        return false;
    }
    const auto blocks = output.first(count / block_size);
    const auto gate = batch.gate.first(count);
    const auto up = batch.up.first(count);
    if (overlaps(blocks, gate) || overlaps(blocks, up)) {
        return false;
    }
    if (scratch) {
        if (scratch->size() < count) {
            return false;
        }
        const auto tmp = scratch->first(count);
        return !overlaps(tmp, gate) && !overlaps(tmp, up) && !overlaps(tmp, blocks);
    }
    return true;
}

} // namespace swiglu_q8::detail
