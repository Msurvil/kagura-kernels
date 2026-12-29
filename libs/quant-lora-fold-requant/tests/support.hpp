#pragma once

#include <qlfr/fold.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); \
} } while (false)

namespace test {
using qlfr::Format;
using qlfr::Status;
using Bytes = std::vector<std::uint8_t>;
using Floats = std::vector<float>;

inline constexpr std::array formats{Format::mxfp4, Format::mxfp8, Format::q8_0};

inline Floats random_values(std::size_t n, std::uint32_t seed, float scale = 1) {
    Floats result(n);
    for (float& x : result) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        x = (static_cast<float>(static_cast<int>(seed >> 8) - 8388608) * 0x1p-23f) * scale;
    }
    return result;
}

inline Bytes encode(std::size_t rows, std::size_t cols, Format format, const Floats& values) {
    CHECK(values.size() == rows * cols);
    Bytes bytes(qlfr::encoded_size(format, rows, cols));
    const auto width = qlfr::block_bytes(format);
    std::size_t pos = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; j += qlfr::block_size) {
            const auto n = std::min(qlfr::block_size, cols - j);
            CHECK(qlfr::quantize_block(format, std::span(values).subspan(i * cols + j, n),
                                      std::span(bytes).subspan(pos, width)) == Status::ok);
            pos += width;
        }
    }
    return bytes;
}

inline Floats decode(qlfr::Matrix base) {
    Floats values(base.rows * base.cols);
    const auto width = qlfr::block_bytes(base.format);
    std::size_t pos = 0;
    for (std::size_t i = 0; i < base.rows; ++i) {
        for (std::size_t j = 0; j < base.cols; j += qlfr::block_size) {
            const auto n = std::min(qlfr::block_size, base.cols - j);
            CHECK(qlfr::dequantize_block(base.format, base.data.subspan(pos, width),
                  std::span(values).subspan(i * base.cols + j, n)) == Status::ok);
            pos += width;
        }
    }
    return values;
}

// Deliberately dense and indexed by matrix coordinates, independent of tiling.
inline Floats reference(qlfr::Matrix base, std::span<const qlfr::Adapter> adapters) {
    auto dense = test::decode(base);
    for (const auto& ad : adapters) {
        for (std::size_t i = 0; i < base.rows; ++i) {
            for (std::size_t j = 0; j < base.cols; ++j) {
                float dot = 0;
                for (std::size_t p = 0; p < ad.rank; ++p) {
                    dot = std::fma(ad.b[i * ad.rank + p], ad.a[p * base.cols + j], dot);
                }
                auto& w = dense[i * base.cols + j];
                w = std::fma(ad.alpha / static_cast<float>(ad.rank), dot, w);
            }
        }
    }
    return dense;
}

inline bool same_metrics(const qlfr::Metrics& x, const qlfr::Metrics& y) {
    return x.cosine == y.cosine && x.max_abs_error == y.max_abs_error &&
           x.sqnr_db == y.sqnr_db && x.sqnr_before_db == y.sqnr_before_db &&
           x.sqnr_delta_db == y.sqnr_delta_db;
}

} // namespace test
