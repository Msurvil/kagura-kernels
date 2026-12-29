// SPDX-License-Identifier: MIT
#include <varint_bitpack_simd.hpp>
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace vbs {
namespace {

constexpr std::uint32_t difference(std::int32_t x, std::int32_t base) noexcept {
    return static_cast<std::uint32_t>(x) - static_cast<std::uint32_t>(base);
}

constexpr std::int32_t add(std::int32_t base, std::uint32_t offset) noexcept {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(base) + offset);
}

} // namespace

bool delta_encode(std::span<const std::int32_t> values, std::span<std::uint32_t> deltas,
                  DeltaMode mode, std::int32_t previous) noexcept {
    if (values.size() != deltas.size()) {
        return false;
    }
    if (mode == DeltaMode::Monotonic) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (values[i] < previous) {
                return false;
            }
            deltas[i] = difference(values[i], previous);
            previous = values[i];
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto d = static_cast<std::int32_t>(difference(values[i], previous));
            deltas[i] = static_cast<std::uint32_t>(zigzag_encode(d));
            previous = values[i];
        }
    }
    return true;
}

bool delta_decode(std::span<const std::uint32_t> deltas, std::span<std::int32_t> values,
                  DeltaMode mode, std::int32_t previous) noexcept {
    if (values.size() != deltas.size()) {
        return false;
    }
    if (mode == DeltaMode::Monotonic) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (deltas[i] > difference(INT32_MAX, previous)) {
                return false;
            }
            previous = add(previous, deltas[i]);
            values[i] = previous;
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            previous = add(previous, static_cast<std::uint32_t>(zigzag_decode(deltas[i])));
            values[i] = previous;
        }
    }
    return true;
}

std::size_t token_bound(std::size_t count) noexcept {
    const std::size_t blocks = count / 128 + (count % 128 != 0);
    const std::size_t headers = 10 + 6 * blocks;
    if (count > (std::numeric_limits<std::size_t>::max() - headers) / 4) {
        return 0;
    }
    return headers + 4 * count;
}

namespace {

enum class Mode : unsigned { Frame = 0, Monotonic = 1, ZigZag = 2 };
using Residuals = std::array<std::uint32_t, BitPack128::count>;

constexpr std::size_t payload_size(std::size_t count, unsigned width) noexcept {
    return (count * width + 7) / 8;
}

bool encode_block(std::span<const std::int32_t> block, std::span<std::uint8_t>& dst,
                  const detail::Kernels& kernels) noexcept {
    auto lo = block.front();
    auto hi = lo;
    bool sorted = true;
    for (std::size_t i = 1; i < block.size(); ++i) {
        lo = std::min(lo, block[i]);
        hi = std::max(hi, block[i]);
        sorted &= block[i - 1] <= block[i];
    }

    Residuals data;
    auto residuals = std::span{data}.first(block.size());
    auto base = block.front();
    auto mode = sorted ? Mode::Monotonic : Mode::ZigZag;
    const auto delta_mode = sorted ? DeltaMode::Monotonic : DeltaMode::ZigZag;
    if (!delta_encode(block, residuals, delta_mode, base)) {
        return false;
    }
    // Pad only the scratch array for width detection. The tail on disk is dense.
    std::fill(data.begin() + static_cast<std::ptrdiff_t>(block.size()), data.end(), 0u);
    unsigned width = kernels.width(data.data());
    const auto frame_width = static_cast<unsigned>(std::bit_width(difference(hi, lo)));
    const auto cost = [&](std::int32_t origin, unsigned bits) {
        return varint_size(zigzag_encode(origin)) + payload_size(block.size(), bits);
    };
    if (cost(lo, frame_width) <= cost(base, width)) {
        mode = Mode::Frame;
        base = lo;
        width = frame_width;
        for (std::size_t i = 0; i < block.size(); ++i) {
            data[i] = difference(block[i], base);
        }
    }

    if (dst.size() < 1 + cost(base, width)) {
        return false;
    }
    dst[0] = static_cast<std::uint8_t>((static_cast<unsigned>(mode) << 6) | width);
    const auto n = encode_varint_i64(base, dst.subspan(1));
    dst = dst.subspan(1 + n);
    if (block.size() == data.size()) {
        kernels.pack(data.data(), dst.data(), width);
    } else if (width != 0) {
        BitWriter writer(dst);
        for (auto value : residuals) {
            if (!writer.write(value, width)) {
                return false;
            }
        }
    }
    dst = dst.subspan(payload_size(block.size(), width));
    return true;
}

bool decode_block(std::span<const std::uint8_t>& src, std::span<std::int32_t> block,
                  const detail::Kernels& kernels) noexcept {
    if (src.empty()) {
        return false;
    }
    const auto mode = static_cast<Mode>(src[0] >> 6);
    const unsigned width = src[0] & 63u;
    if (mode > Mode::ZigZag || width > 32) {
        return false;
    }
    std::int64_t origin;
    const auto n = decode_varint_i64(src.subspan(1), origin);
    if (!n || origin < INT32_MIN || origin > INT32_MAX) {
        return false;
    }
    const auto base = static_cast<std::int32_t>(origin);
    src = src.subspan(1 + n);
    const auto bytes = payload_size(block.size(), width);
    if (src.size() < bytes) {
        return false;
    }
    Residuals data;
    auto residuals = std::span{data}.first(block.size());
    if (block.size() == data.size()) {
        kernels.unpack(src.data(), data.data(), width);
    } else if (width == 0) {
        std::fill(residuals.begin(), residuals.end(), 0u);
    } else {
        const unsigned used = static_cast<unsigned>((block.size() * width) % 8);
        if (used && (src[bytes - 1] >> used) != 0) {
            return false;
        }
        BitReader reader(src.first(bytes));
        for (auto& value : residuals) {
            std::uint64_t bits;
            if (!reader.read(width, bits)) {
                return false;
            }
            value = static_cast<std::uint32_t>(bits);
        }
    }
    src = src.subspan(bytes);
    if (mode == Mode::Frame) {
        const auto limit = difference(INT32_MAX, base);
        for (std::size_t i = 0; i < block.size(); ++i) {
            if (data[i] > limit) {
                return false;
            }
            block[i] = add(base, data[i]);
        }
        return true;
    }
    const auto delta_mode = mode == Mode::Monotonic ? DeltaMode::Monotonic : DeltaMode::ZigZag;
    return data[0] == 0 && delta_decode(residuals, block, delta_mode, base);
}

} // namespace

std::size_t encode_tokens(std::span<const std::int32_t> tokens,
                          std::span<std::uint8_t> dst) noexcept {
    const auto capacity = dst.size();
    const auto n = encode_varint_u64(tokens.size(), dst);
    if (!n) {
        return 0;
    }
    dst = dst.subspan(n);
    const auto& kernels = detail::auto_kernels();
    while (!tokens.empty()) {
        const auto count = std::min(tokens.size(), BitPack128::count);
        if (!encode_block(tokens.first(count), dst, kernels)) {
            return 0;
        }
        tokens = tokens.subspan(count);
    }
    return capacity - dst.size();
}

bool decode_tokens(std::span<const std::uint8_t> src, std::span<std::int32_t> tokens) noexcept {
    std::uint64_t count;
    const auto n = decode_varint_u64(src, count);
    if (!n || count != tokens.size()) {
        return false;
    }
    src = src.subspan(n);
    const auto& kernels = detail::auto_kernels();
    while (!tokens.empty()) {
        const auto size = std::min(tokens.size(), BitPack128::count);
        if (!decode_block(src, tokens.first(size), kernels)) {
            return false;
        }
        tokens = tokens.subspan(size);
    }
    return src.empty();
}

} // namespace vbs
