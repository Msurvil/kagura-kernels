#pragma once

#include "ocs/channels.hpp"

namespace ocs {

enum class OutlierFormat { fp16, bf16 };
enum class BulkFormat { q4 = 4, q2 = 2 };
enum class Kernel { automatic, scalar, avx2 };

struct Packing {
    OutlierFormat outlier = OutlierFormat::fp16;
    BulkFormat bulk = BulkFormat::q4;
};

class PackedWeights {
public:
    static constexpr std::size_t block_size = 32;

    const Channels& channels() const noexcept { return channels_; }
    std::size_t rows() const noexcept { return rows_; }
    Packing format() const noexcept { return format_; }
    std::size_t blocks_per_row() const noexcept { return blocks_per_row_; }
    std::size_t bytes_per_row() const noexcept { return bytes_per_row_; } // bulk codes only
    std::span<const std::uint16_t> outliers() const noexcept { return outliers_; }
    std::span<const std::uint8_t> codes() const noexcept { return codes_; }
    std::span<const float> scales() const noexcept { return scales_; }
    std::size_t payload_bytes() const noexcept;
    std::size_t storage_bytes() const noexcept;

private:
    friend PackedWeights repack(MatrixView, const Channels&, Packing);
    PackedWeights(std::size_t rows, const Channels& channels, Packing format);

    Channels channels_;
    std::size_t rows_, blocks_per_row_, bytes_per_row_;
    Packing format_;
    std::vector<std::uint16_t> outliers_;
    std::vector<std::uint8_t> codes_;
    std::vector<float> scales_;
};

PackedWeights repack(MatrixView weights, const Channels& channels, Packing format = {});
void unpack(const PackedWeights& weights, std::span<float> dense);
bool avx2_available() noexcept;

// x_out and x_bulk are in the order of the two index tables. y must not alias either.
void split_gemv(const PackedWeights& weights, std::span<const float> x_out,
                std::span<const float> x_bulk, std::span<float> y,
                Kernel kernel = Kernel::automatic);

} // namespace ocs
