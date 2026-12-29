#include "detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace qlfr {
namespace {

constexpr auto limit = std::numeric_limits<std::size_t>::max();
constexpr auto infinity = std::numeric_limits<double>::infinity();

using PackedBlock = std::array<std::uint8_t, block_bytes(Format::q8_0)>;
using FloatBlock = std::array<float, block_size>;

constexpr std::size_t workspace_overhead(Format target) noexcept {
    return sizeof(PackedBlock) + sizeof(FloatBlock) +
           (target == Format::q8_0 ? 0 : sizeof(detail::MxCodes));
}

using detail::overlaps;

Status validate(Matrix base, std::span<const Adapter> adapters, Output out,
                std::span<float> scratch, Options options, bool write) noexcept {
    if (!block_bytes(base.format) || !block_bytes(out.format)) {
        return Status::invalid_format;
    }
    const auto input_size = encoded_size(base.format, base.rows, base.cols);
    const auto output_size = encoded_size(out.format, base.rows, base.cols);
    const auto need = scratch_elements(base.rows, base.cols, options.tile_rows);
    if (!input_size || !output_size || !need) {
        return Status::invalid_shape;
    }
    if (base.data.size() != input_size || (write && out.data.size() != output_size)) {
        return Status::size_mismatch;
    }
    if (scratch.size() < need) {
        return Status::insufficient_scratch;
    }
    if (overlaps(scratch, base.data) || overlaps(scratch, out.data) ||
        overlaps(scratch, adapters) || overlaps(out.data, adapters) ||
        (overlaps(base.data, out.data) &&
         (base.format != out.format || base.data.data() != out.data.data()))) {
        return Status::overlap;
    }
    for (const auto& ad : adapters) {
        constexpr auto max_floats = limit / sizeof(float);
        if (!ad.rank || !std::isfinite(ad.alpha) || ad.rank > max_floats / base.rows ||
            ad.rank > max_floats / base.cols || ad.a.size() != ad.rank * base.cols ||
            ad.b.size() != base.rows * ad.rank) {
            return Status::invalid_adapter;
        }
        if (overlaps(scratch, ad.a) || overlaps(scratch, ad.b) ||
            overlaps(out.data, ad.a) || overlaps(out.data, ad.b)) {
            return Status::overlap;
        }
    }
    return Status::ok;
}

double sqnr(double signal, double noise) noexcept {
    if (noise == 0) {
        return infinity;
    }
    return signal == 0 ? -infinity : 10 * std::log10(signal / noise);
}

struct Sums {
    double signal{};
    double output{};
    double product{};
    double before{};
    double after{};
    double max_error{};

    void compare(double x, double y) noexcept {
        signal += x * x;
        output += y * y;
        product += x * y;
        const double error = std::abs(x - y);
        after += error * error;
        max_error = std::max(max_error, error);
    }

    Metrics finish(std::size_t bytes) const noexcept {
        const double cosine = (signal && output)
            ? std::clamp(product / std::sqrt(signal * output), -1.0, 1.0)
            : static_cast<double>(signal == output);
        return {cosine, max_error, sqnr(signal, before), sqnr(signal, after),
                before == after ? 0 : sqnr(before, after), bytes};
    }
};

Result run(Matrix base, std::span<const Adapter> adapters, Output out,
           std::span<float> scratch, Options options, bool write) noexcept {
    const auto check = validate(base, adapters, out, scratch, options, write);
    if (check != Status::ok) {
        return {check};
    }
    detail::AddBlock add = detail::add_scalar;
    switch (options.kernel) {
    case Kernel::scalar: break;
    case Kernel::automatic:
    case Kernel::avx2_fma:
        if (avx2_fma_available()) {
#ifdef QLFR_AVX2
            add = detail::add_avx2;
#endif
        } else if (options.kernel == Kernel::avx2_fma) {
            return {Status::unsupported_kernel};
        }
        break;
    default: return {Status::unsupported_kernel};
    }

    const auto src_width = block_bytes(base.format);
    const auto dst_width = block_bytes(out.format);
    PackedBlock storage;
    const auto encoded = std::span(storage).first(dst_width);
    FloatBlock merged;
    Sums sums;
    std::size_t source = 0;
    std::size_t dest = 0;
    const auto load = [&](std::span<float> block) {
        const auto bytes = base.data.subspan(source, src_width);
        source += src_width;
        return dequantize_block(base.format, bytes, block);
    };

    // A tensor that would fit in one tile streams directly through a
    // single block. Never stage an entire multi-block tensor in FP32.
    const bool direct = base.rows <= options.tile_rows;
    for (std::size_t first = 0; first < base.rows;) {
        const auto height = std::min(options.tile_rows, base.rows - first);
        if (!direct) {
            for (std::size_t row = 0; row < height * base.cols; row += base.cols) {
                for (std::size_t j = 0; j < base.cols; j += block_size) {
                    auto block = scratch.subspan(row + j, std::min(block_size, base.cols - j));
                    if (const auto status = load(block); status != Status::ok) {
                        return {status};
                    }
                }
            }
        }
        for (std::size_t i = 0; i < height; ++i) {
            for (std::size_t j = 0; j < base.cols; j += block_size) {
                const auto count = std::min(block_size, base.cols - j);
                auto block = scratch.subspan(direct ? 0 : i * base.cols + j, count);
                if (direct) {
                    if (const auto status = load(block); status != Status::ok) {
                        return {status};
                    }
                }
                std::copy(block.begin(), block.end(), merged.begin());
                for (const auto& ad : adapters) {
                    const float scale = ad.alpha / static_cast<float>(ad.rank);
                    add(merged.data(), ad.b.data() + (first + i) * ad.rank, ad.a.data() + j,
                        ad.rank, base.cols, count, scale);
                }
                const auto status = detail::encode(out.format, std::span(merged).first(count),
                                                   encoded, add != detail::add_scalar);
                if (status != Status::ok) {
                    return {status};
                }
                for (std::size_t k = 0; k < count; ++k) {
                    const double e = static_cast<double>(merged[k]) - block[k];
                    sums.before += e * e;
                }
                // The base is no longer needed. Decode into its tile slot.
                if (dequantize_block(out.format, encoded, block) != Status::ok) {
                    return {Status::invalid_data};
                }
                for (std::size_t k = 0; k < count; ++k) {
                    sums.compare(merged[k], block[k]);
                }
                if (write) {
                    std::copy(encoded.begin(), encoded.end(), out.data.data() + dest);
                }
                dest += dst_width;
            }
        }
        first += height;
    }
    const auto tile_bytes = scratch_elements(base.rows, base.cols, options.tile_rows) * sizeof(float);
    return {Status::ok, sums.finish(tile_bytes + workspace_overhead(out.format))};
}

} // namespace

std::size_t scratch_elements(std::size_t rows, std::size_t cols, std::size_t tile_rows) noexcept {
    constexpr auto capacity = (limit - workspace_overhead(Format::mxfp4)) / sizeof(float);
    if (!rows || !tile_rows || !cols || cols > capacity) {
        return 0;
    }
    if (rows <= tile_rows) {
        return std::min(cols, block_size);
    }
    return tile_rows <= capacity / cols ? tile_rows * cols : 0;
}

Result fold(Matrix base, std::span<const Adapter> adapters, Output output,
            std::span<float> scratch, Options options) noexcept {
    return run(base, adapters, output, scratch, options, true);
}

Result estimate(Matrix base, std::span<const Adapter> adapters, Format target,
                std::span<float> scratch, Options options) noexcept {
    return run(base, adapters, {target, {}}, scratch, options, false);
}

} // namespace qlfr
