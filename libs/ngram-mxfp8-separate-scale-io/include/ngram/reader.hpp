#pragma once

#include "ngram/block_file.hpp"
#include "ngram/planner.hpp"

#include <memory>
#include <span>
#include <vector>

namespace ngram {

std::uint32_t crc32(std::span<const Byte> bytes) noexcept;

// Borrowed resources. When present, checksums cover every whole padded sector.
struct TensorSource {
    const BlockFile& file;
    std::span<const std::uint32_t> checksums = {};
};

class TableIoReader {
public:
    TableIoReader(SeparateScaleLayout layout, TensorSource codes, TensorSource scales,
                  std::size_t max_batch, std::size_t max_extent_bytes);

    // Outputs are dense in input order and must not overlap each other or sources.
    void read_raw(const ReadPlan& plan, std::span<Byte> codes, std::span<Byte> scales);
    void read_decoded(const ReadPlan& plan, std::span<float> output);

private:
    struct FreeAligned {
        void operator()(Byte* data) const noexcept;
    };
    void validate(const ReadPlan& plan) const;
    std::span<const Byte> read_extent(Tensor tensor, ByteRange bytes);
    template<class Visitor>
    void visit_rows(const ReadPlan& plan, Tensor tensor, Visitor visit);

    SeparateScaleLayout layout_;
    TensorSource codes_;
    TensorSource scales_;
    std::size_t max_batch_;
    std::size_t max_extent_;
    std::unique_ptr<Byte, FreeAligned> buffer_;
    std::vector<Byte> staged_scales_;
};

} // namespace ngram
