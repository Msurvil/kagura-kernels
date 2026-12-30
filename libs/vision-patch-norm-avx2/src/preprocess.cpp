#include "filters.hpp"

#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace vision_patch_norm {
namespace {

using detail::Axis;
using detail::Window;

struct Layout {
    std::size_t x_taps;
    std::size_t y_taps;
    std::size_t doubles;
};

// Keep every offset representable as a pointer difference, including on
// platforms where size_t is narrower than the product of two dimensions.
bool extend(std::size_t& value, std::size_t factor, std::size_t extra = 0) noexcept {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (extra > limit || (value && factor > (limit - extra) / value)) {
        return false;
    }
    value = value * factor + extra;
    return true;
}

Requirements calculate(Image image, std::span<const Roi> tiles,
                       const Options& opt, Layout& layout) noexcept {
    if (image.width <= 0 || image.height <= 0 || tiles.empty() ||
        opt.width <= 0 || opt.height <= 0 || opt.patch_size < 0 ||
        (opt.patch_size && (opt.width % opt.patch_size || opt.height % opt.patch_size)) ||
        (opt.filter != Filter::bilinear && opt.filter != Filter::bicubic)) {
        return {Status::invalid_argument, 0, 0};
    }
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(opt.mean[c]) || !std::isfinite(opt.stddev[c]) || opt.stddev[c] <= 0) {
            return {Status::invalid_argument, 0, 0};
        }
    }
    std::size_t row_bytes = image.width;
    if (!extend(row_bytes, 3)) {
        return {Status::size_overflow, 0, 0};
    }
    if (image.stride_bytes < row_bytes) {
        return {Status::invalid_argument, 0, 0};
    }
    std::size_t input_bytes = image.height - 1;
    if (!extend(input_bytes, image.stride_bytes, row_bytes)) {
        return {Status::size_overflow, 0, 0};
    }
    if (image.pixels.size() < input_bytes) {
        return {Status::insufficient_input, 0, 0};
    }

    int max_width = 0;
    int max_height = 0;
    for (const auto& tile : tiles) {
        if (tile.x < 0 || tile.y < 0 || tile.width <= 0 || tile.height <= 0 ||
            tile.x > image.width - tile.width || tile.y > image.height - tile.height) {
            return {Status::roi_out_of_bounds, 0, 0};
        }
        max_width = std::max(max_width, tile.width);
        max_height = std::max(max_height, tile.height);
    }
    const std::size_t width = opt.width;
    std::size_t elements = tiles.size();
    if (!extend(elements, width) || !extend(elements, opt.height) || !extend(elements, 3) ||
        elements > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float)) {
        return {Status::size_overflow, 0, 0};
    }

    layout.x_taps = Axis(max_width, opt.width, opt.filter).capacity();
    layout.y_taps = Axis(max_height, opt.height, opt.filter).capacity();
    layout.doubles = width;
    std::size_t samples = max_width;
    std::size_t bytes = width;
    if (!extend(samples, 3, 1) || !extend(layout.doubles, layout.x_taps, layout.y_taps) ||
        !extend(layout.doubles, 1, samples) ||
        !extend(bytes, sizeof(Window), alignof(Window) - 1)) {
        return {Status::size_overflow, 0, 0};
    }
    std::size_t workspace = layout.doubles;
    if (!extend(workspace, sizeof(double), bytes)) {
        return {Status::size_overflow, 0, 0};
    }
    return {Status::ok, elements, workspace};
}

template <class T>
Status run(Image image, std::span<const Roi> tiles, const Options& opt,
           std::span<T> output, std::span<std::byte> workspace, Backend backend) noexcept {
    Layout layout{};
    const auto sizes = calculate(image, tiles, opt, layout);
    if (sizes.status != Status::ok) {
        return sizes.status;
    }
    if (output.size() < sizes.elements) {
        return Status::insufficient_output;
    }
    if (workspace.size() < sizes.workspace_bytes) {
        return Status::insufficient_workspace;
    }
    if (backend != Backend::automatic && backend != Backend::scalar && backend != Backend::avx2) {
        return Status::invalid_argument;
    }
    const bool available = avx2_available();
    if (!available && backend == Backend::avx2) {
        return Status::unsupported_backend;
    }
    constexpr bool bf16 = std::is_same_v<T, BFloat16>;
    auto kernel = detail::scalar_kernel(bf16);
#ifdef VPN_X86
    if (available) {
        kernel = detail::avx2_kernel(bf16, backend == Backend::scalar);
    }
#endif

    const std::size_t width = opt.width;
    const std::size_t height = opt.height;
    // CHW is a single rectangular block spanning the entire output.
    const std::size_t block_width = opt.patch_size ? opt.patch_size : width;
    const std::size_t block_height = opt.patch_size ? opt.patch_size : height;
    const std::size_t plane = block_width * block_height;
    const std::size_t band = 3 * width * block_height;

    // The sizing pass reserved alignment slack. Non-allocating placement new
    // starts both array lifetimes even when the workspace is reused.
    void* start = workspace.data();
    auto space = workspace.size();
    const auto payload = sizes.workspace_bytes - (alignof(Window) - 1);
    if (!std::align(alignof(Window), payload, start, space)) {
        return Status::insufficient_workspace;
    }
    auto* windows = ::new (start) Window[width];
    auto* x_weights = ::new (static_cast<std::byte*>(start) + width * sizeof(Window))
        double[layout.doubles];
    auto* y_weights = x_weights + layout.x_taps * width;
    auto* filtered = y_weights + layout.y_taps;
    T* destination = output.data();
    for (const auto& tile : tiles) {
        const Axis horizontal(tile.width, opt.width, opt.filter);
        const Axis vertical(tile.height, opt.height, opt.filter);
        for (std::size_t x = 0; x < width; ++x) {
            windows[x] = horizontal.make(x, x_weights + x * layout.x_taps);
        }
        const auto* top = image.pixels.data() + tile.y * image.stride_bytes +
                          3 * static_cast<std::size_t>(tile.x);
        for (std::size_t y = 0; y < height; ++y) {
            const Window wy = vertical.make(y, y_weights);
            const detail::Row row{top + wy.first * image.stride_bytes, image.stride_bytes,
                                  3 * static_cast<std::size_t>(tile.width), wy,
                                  filtered, windows, opt, block_width, plane};
            const auto offset = (y / block_height) * band + (y % block_height) * block_width;
            kernel(row, destination + offset);
        }
        destination += 3 * width * height;
    }
    return Status::ok;
}

} // namespace

Requirements requirements(Image image, std::span<const Roi> tiles, const Options& opt) noexcept {
    Layout layout{};
    return calculate(image, tiles, opt, layout);
}

Status preprocess(Image image, std::span<const Roi> tiles, const Options& opt,
                  std::span<float> output, std::span<std::byte> workspace, Backend backend) noexcept {
    return run(image, tiles, opt, output, workspace, backend);
}

Status preprocess(Image image, std::span<const Roi> tiles, const Options& opt,
                  std::span<BFloat16> output, std::span<std::byte> workspace, Backend backend) noexcept {
    return run(image, tiles, opt, output, workspace, backend);
}

} // namespace vision_patch_norm
