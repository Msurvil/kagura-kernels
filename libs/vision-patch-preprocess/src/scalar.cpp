// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace vision_patch::detail {
namespace {

template<bool Bicubic>
void horizontal(const Byte* src, int src_width, int width, ResizeBlock* blocks, int slot) {
    for (int x = 0; x < width; ++x) {
        auto& block = blocks[x / 8];
        const int lane = x % 8;
        const int base = block.base[lane];
        const float t = block.fraction[lane];
        const auto sample = [&](int offset, int c) -> float {
            return src[3 * std::clamp(base + offset, 0, src_width - 1) + c];
        };
        for (int c = 0; c < 3; ++c) {
            const float b = sample(0, c), next = sample(1, c);
            if constexpr (Bicubic)
                block.row[slot][c][lane] = cubic(sample(-1, c), b, next, sample(2, c), t);
            else
                block.row[slot][c][lane] = std::fma(t, next - b, b);
        }
    }
}

template<bool Bicubic>
void vertical(Byte* dst, int width, const ResizeBlock* blocks, const int* slots, float t) {
    for (int x = 0; x < width; ++x) {
        const auto& block = blocks[x / 8];
        for (int c = 0; c < 3; ++c) {
            const auto sample = [&](int j) { return block.row[slots[j]][c][x % 8]; };
            float v;
            if constexpr (Bicubic) v = cubic(sample(0), sample(1), sample(2), sample(3), t);
            else v = std::fma(t, sample(1) - sample(0), sample(0));
            dst[3 * x + c] = static_cast<Byte>(std::clamp(v + 0.5f, 0.0f, 255.0f));
        }
    }
}

struct Converter {
    const Normalization& norm;

    template<class T>
    void planar(const Byte* row, T* out, int w, std::size_t plane) const noexcept {
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                out[plane * static_cast<std::size_t>(c) + static_cast<std::size_t>(x)] = normalized<T>(row[3 * x + c], norm, c);
    }

    template<class T>
    void interleaved(const Byte* row, T* out, int count) const noexcept {
        for (int i = 0; i < count; ++i) out[i] = normalized<T>(row[i], norm, i % 3);
    }
};

template<class T>
void pack(Image src, T* dst, Size patch, const Normalization& norm) {
    pack_rows(src, dst, patch, Converter{norm});
}

}  // namespace

const Kernels scalar{
    [](const Byte* src, int sw, int w, Filter f, ResizeBlock* blocks, int slot) {
        if (f == Filter::Bicubic) horizontal<true>(src, sw, w, blocks, slot);
        else horizontal<false>(src, sw, w, blocks, slot);
    },
    [](Byte* dst, int w, Filter f, const ResizeBlock* blocks, const int* slots, float t) {
        if (f == Filter::Bicubic) vertical<true>(dst, w, blocks, slots, t);
        else vertical<false>(dst, w, blocks, slots, t);
    },
    pack<float>, pack<Half>
};

}  // namespace vision_patch::detail
