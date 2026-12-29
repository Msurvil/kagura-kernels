// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <limits>

#if defined(VISION_PATCH_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(VISION_PATCH_HAS_AVX2)
#include <cpuid.h>
#endif

namespace vision_patch {
namespace {

using Wide = std::int64_t;
constexpr int int_max = std::numeric_limits<int>::max();

#ifdef VISION_PATCH_HAS_AVX2
bool has_avx2_fma() noexcept {
    constexpr unsigned cpu_features = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & cpu_features) != cpu_features) return false;
    if ((_xgetbv(0) & 6u) != 6u) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7 || !__get_cpuid(1, &a, &b, &c, &d)) return false;
    if ((c & cpu_features) != cpu_features) return false;
    unsigned lo, hi;
    __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6u) != 6u) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 5)) != 0;
#endif
}
#endif

const detail::Kernels* select(Backend mode) noexcept {
    if (mode == Backend::Auto) mode = native_backend();
    if (mode == Backend::Scalar) return &detail::scalar;
#ifdef VISION_PATCH_HAS_AVX2
    if (mode == Backend::AVX2 && native_backend() == Backend::AVX2) return &detail::avx2;
#endif
    return nullptr;
}

// Exact comparison of a/b with c/d using continued fractions. Cross products
// of source dimensions and grid dimensions could overflow 64 bits.
int compare_ratio(Wide a, Wide b, Wide c, Wide d) noexcept {
    int sign = 1;
    for (;;) {
        if (a / b != c / d) return a / b > c / d ? sign : -sign;
        a %= b;
        c %= d;
        if (!a || !c) return a == c ? 0 : (a ? sign : -sign);
        std::swap(a, b);
        std::swap(c, d);
        sign = -sign;
    }
}

struct Candidate {
    int rows, cols;
    Wide used, total;
    bool full_resolution;

    bool better_than(const Candidate& other) const noexcept {
        if (!other.rows) return true;
        const int cmp = compare_ratio(used, total, other.used, other.total);
        if (cmp != 0) return cmp > 0;
        if (full_resolution != other.full_resolution) return full_resolution;
        const int area = rows * cols;
        const int old_area = other.rows * other.cols;
        if (area != old_area) return full_resolution ? area < old_area : area > old_area;
        return rows < other.rows;
    }
};

template<class Byte>
Status validate(BasicImage<Byte>& image) noexcept {
    const auto [w, h] = image.size;
    if (w <= 0 || w > int_max / 3 || h <= 0) return Status::InvalidArgument;
    const auto bytes = static_cast<std::size_t>(3 * w);
    if (!image.stride) image.stride = bytes;
    if (image.stride < bytes) return Status::InvalidArgument;
    if (image.data.size() < bytes ||
        (image.data.size() - bytes) / image.stride < static_cast<std::size_t>(h - 1))
        return Status::BufferTooSmall;
    return Status::Ok;
}

int tile_edge(Size canvas, const Grid& grid) noexcept {
    if (canvas != grid.canvas || grid.rows <= 0 || grid.cols <= 0 ||
        canvas.width % grid.cols || canvas.height % grid.rows) return 0;
    const int edge = canvas.width / grid.cols;
    return edge == canvas.height / grid.rows ? edge : 0;
}

template<class Byte>
BasicImage<Byte> subimage(BasicImage<Byte> image, int x, int y, Size size) noexcept {
    const auto offset = image.stride * static_cast<std::size_t>(y) + static_cast<std::size_t>(3 * x);
    const auto length = image.stride * static_cast<std::size_t>(size.height - 1)
                        + static_cast<std::size_t>(3 * size.width);
    return {image.data.subspan(offset, length), size, image.stride};
}

template<class T>
Status pack(Image image, std::span<T> out, Size patch, const Normalization& norm,
            Backend mode, bool planar) noexcept {
    const auto result = validate(image);
    if (result != Status::Ok) return result;
    const auto [w, h] = image.size;
    if (!planar && (patch.width <= 0 || patch.height <= 0 ||
                    w % patch.width != 0 || h % patch.height != 0))
        return Status::InvalidArgument;
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(norm.mean[c]) || !std::isfinite(norm.stddev[c]) ||
            norm.stddev[c] <= 0.0f) return Status::InvalidArgument;
    }
    // Image validation also bounds the number of elements in a dense tensor.
    const auto elements = static_cast<std::size_t>(3 * w) * static_cast<std::size_t>(h);
    if (out.size() < elements) return Status::BufferTooSmall;
    const auto* kernels = select(mode);
    if (!kernels) return Status::UnsupportedBackend;
    if constexpr (std::is_same_v<T, float>) kernels->pack_f32(image, out.data(), patch, norm);
    else kernels->pack_f16(image, out.data(), patch, norm);
    return Status::Ok;
}

struct Sample {
    int base;
    float fraction;
};

Sample coordinate(int x, int source, int target) noexcept {
    // (x + 1/2) * source / target - 1/2. Round only the fractional part.
    const auto numerator = (2LL * x + 1) * source - target;
    const auto denominator = 2LL * target;
    const int base = numerator < 0 ? -1 : static_cast<int>(numerator / denominator);
    const auto remainder = numerator - denominator * base;
    return {base, static_cast<float>(static_cast<double>(remainder) / static_cast<double>(denominator))};
}

}  // namespace

Backend native_backend() noexcept {
#ifdef VISION_PATCH_HAS_AVX2
    static const Backend best = has_avx2_fma() ? Backend::AVX2 : Backend::Scalar;
    return best;
#else
    return Backend::Scalar;
#endif
}

Grid plan_grid(Size source, int tile_size, int max_tiles) noexcept {
    if (source.width <= 0 || source.height <= 0 || tile_size <= 0 || max_tiles <= 0) return {};
    const auto w = static_cast<Wide>(source.width);
    const auto h = static_cast<Wide>(source.height);
    const auto tile = static_cast<Wide>(tile_size);
    const int limit = int_max / tile_size;  // canvas dimensions must fit Size
    Candidate best{};
    const auto consider = [&](int rows, int cols) {
        const Wide a = w * rows, b = h * cols;
        const Candidate next{rows, cols, std::min(a, b), std::max(a, b),
                             tile * cols >= w && tile * rows >= h};
        if (next.better_than(best)) best = next;
    };
    // One dimension is at most sqrt(budget). For a fixed side, occupancy
    // increases up to the exact aspect match and decreases thereafter.
    for (int side = 1; side <= limit && side <= max_tiles / side; ++side) {
        const int cap = std::min(limit, max_tiles / side);
        const auto nearest = [=](Wide num, Wide den) {
            return static_cast<int>(std::clamp<Wide>(num * side / den, 1, cap));
        };
        const int cols = nearest(w, h);
        const int rows = nearest(h, w);
        consider(side, cols);
        if (cols < cap) consider(side, cols + 1);
        consider(rows, side);
        if (rows < cap) consider(rows + 1, side);
    }
    const Size canvas{best.cols * tile_size, best.rows * tile_size};
    Size content = canvas;
    if (w * canvas.height > h * canvas.width)
        content.height = std::max(1, static_cast<int>((h * canvas.width + w / 2) / w));
    else
        content.width = std::max(1, static_cast<int>((w * canvas.height + h / 2) / h));
    return {best.rows, best.cols, canvas, content, (canvas.width - content.width) / 2,
            (canvas.height - content.height) / 2};
}

Status resize_rgb_u8(Image src, MutableImage dst, Filter filter,
                     std::span<ResizeBlock> scratch, Backend mode) noexcept {
    if (const auto s = validate(src); s != Status::Ok) return s;
    if (const auto s = validate(dst); s != Status::Ok) return s;
    if (filter != Filter::Bilinear && filter != Filter::Bicubic) return Status::InvalidArgument;
    const auto blocks = resize_scratch_blocks(dst.size.width);
    if (scratch.size() < blocks) return Status::BufferTooSmall;
    const auto* kernels = select(mode);
    if (!kernels) return Status::UnsupportedBackend;

    const auto [w, h] = dst.size;
    for (std::size_t i = 0; i < blocks; ++i) {
        for (int lane = 0; lane < 8; ++lane) {
            const int x = std::min(static_cast<int>(8 * i) + lane, w - 1);
            const auto sample = coordinate(x, src.size.width, w);
            scratch[i].base[lane] = sample.base;
            scratch[i].fraction[lane] = sample.fraction;
        }
    }

    const int taps = filter == Filter::Bilinear ? 2 : 4;
    int cached[] = {-1, -1, -1, -1};
    for (int y = 0; y < h; ++y) {
        const auto [base, t] = coordinate(y, src.size.height, h);
        int slots[4]{};
        for (int k = 0; k < taps; ++k) {
            const auto row = static_cast<int>(std::clamp<long long>(
                static_cast<long long>(base) + k - (taps == 4), 0, src.size.height - 1));
            // At most 'taps' consecutive rows are live. Distinct live rows never collide.
            const int slot = row % taps;
            slots[k] = slot;
            if (cached[slot] != row) {
                const auto* input = src.data.data() + src.stride * static_cast<std::size_t>(row);
                kernels->horizontal(input, src.size.width, w, filter, scratch.data(), slot);
                cached[slot] = row;
            }
        }
        auto* output = dst.data.data() + dst.stride * static_cast<std::size_t>(y);
        kernels->vertical(output, w, filter, scratch.data(), slots, t);
    }
    return Status::Ok;
}

Status resize_grid_rgb_u8(Image src, MutableImage canvas, const Grid& grid, Filter filter,
                          std::span<ResizeBlock> scratch, Backend mode) noexcept {
    if (const auto s = validate(canvas); s != Status::Ok) return s;
    const auto [w, h] = canvas.size;
    if (!tile_edge(canvas.size, grid) || grid.content.width <= 0 || grid.content.height <= 0 ||
        grid.left < 0 || grid.top < 0 || grid.left > w - grid.content.width ||
        grid.top > h - grid.content.height) return Status::InvalidArgument;
    const auto dst = subimage(canvas, grid.left, grid.top, grid.content);
    const auto status = resize_rgb_u8(src, dst, filter, scratch, mode);
    if (status != Status::Ok || grid.content == canvas.size) return status;
    for (int y = 0; y < h; ++y) {
        auto* row = canvas.data.data() + canvas.stride * static_cast<std::size_t>(y);
        if (y < grid.top || y >= grid.top + grid.content.height) {
            std::fill_n(row, 3 * w, 0);
        } else {
            std::fill_n(row, 3 * grid.left, 0);
            std::fill(row + 3 * (grid.left + grid.content.width), row + 3 * w, 0);
        }
    }
    return Status::Ok;
}

Image grid_tile(Image canvas, const Grid& grid, int row, int col) noexcept {
    if (validate(canvas) != Status::Ok) return {};
    const int edge = tile_edge(canvas.size, grid);
    if (!edge || row < 0 || col < 0 || row >= grid.rows || col >= grid.cols) return {};
    return subimage(canvas, col * edge, row * edge, {edge, edge});
}

Status rgb_u8_to_nchw_f32_norm(Image src, std::span<float> dst, const Normalization& n,
                               Backend b) noexcept {
    return pack(src, dst, {}, n, b, true);
}
Status rgb_u8_to_nchw_f16_norm(Image src, std::span<std::uint16_t> dst, const Normalization& n,
                               Backend b) noexcept {
    return pack(src, dst, {}, n, b, true);
}
Status rgb_u8_to_patches_f32_norm(Image src, std::span<float> dst, Size p,
                                  const Normalization& n, Backend b) noexcept {
    return pack(src, dst, p, n, b, false);
}
Status rgb_u8_to_patches_f16_norm(Image src, std::span<std::uint16_t> dst, Size p,
                                  const Normalization& n, Backend b) noexcept {
    return pack(src, dst, p, n, b, false);
}

}  // namespace vision_patch
