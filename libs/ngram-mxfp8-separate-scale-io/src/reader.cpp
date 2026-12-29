#include "ngram/reader.hpp"

#include "ngram/decoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace ngram {
namespace {

constexpr auto alignment = std::align_val_t{sector_bytes};

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto value = i;
        for (int bit = 0; bit < 8; ++bit) {
            value = (value >> 1) ^ ((value & 1u) ? 0xedb88320u : 0u);
        }
        table[i] = value;
    }
    return table;
}();

std::span<const std::size_t> destinations(const ReadPlan& plan, const ScatterRow& row) {
    return plan.destinations().subspan(row.first_destination, row.destination_count);
}

} // namespace

std::uint32_t crc32(std::span<const Byte> bytes) noexcept {
    std::uint32_t state = 0xffffffffu;
    for (auto byte : bytes) {
        state = (state >> 8) ^ crc_table[(state ^ byte) & 0xffu];
    }
    return ~state;
}

void TableIoReader::FreeAligned::operator()(Byte* data) const noexcept {
    ::operator delete(data, alignment);
}

TableIoReader::TableIoReader(SeparateScaleLayout layout, TensorSource codes,
                             TensorSource scales, std::size_t max_batch,
                             std::size_t max_extent_bytes)
    : layout_(layout), codes_(codes), scales_(scales), max_batch_(max_batch),
      max_extent_(max_extent_bytes) {
    if (!max_extent_ || max_extent_ % sector_bytes) {
        throw std::invalid_argument("extent capacity must be a positive multiple of 4096");
    }
    const auto width = layout_.row_bytes(Tensor::scales);
    if (max_batch_ > std::numeric_limits<std::size_t>::max() / width) {
        throw std::length_error("scale workspace too large");
    }
    for (auto tensor : {Tensor::codes, Tensor::scales}) {
        const auto& source = tensor == Tensor::codes ? codes_ : scales_;
        const auto size = layout_.file_bytes(tensor);
        if (source.file.size_bytes() != size) {
            throw std::runtime_error("unexpected padded tensor size");
        }
        if (!source.checksums.empty() && source.checksums.size() != size / sector_bytes) {
            throw std::invalid_argument("expected one checksum per sector");
        }
    }
    buffer_.reset(static_cast<Byte*>(::operator new(max_extent_, alignment)));
    staged_scales_.resize(static_cast<std::size_t>(max_batch_ * width));
    for (auto tensor : {Tensor::codes, Tensor::scales}) {
        if (layout_.payload_bytes(tensor) % sector_bytes) {
            read_extent(tensor, {layout_.file_bytes(tensor) - sector_bytes, sector_bytes});
        }
    }
}

void TableIoReader::validate(const ReadPlan& plan) const {
    if (plan.layout() != layout_) {
        throw std::invalid_argument("plan belongs to a different table shape");
    }
    if (plan.destinations().size() > max_batch_ || plan.max_extent_bytes() > max_extent_) {
        throw std::length_error("plan exceeds reader capacity");
    }
}

std::span<const Byte> TableIoReader::read_extent(Tensor tensor, ByteRange bytes) {
    const auto& source = tensor == Tensor::codes ? codes_ : scales_;
    std::span<Byte> block(buffer_.get(), static_cast<std::size_t>(bytes.size));
    source.file.read(bytes.offset, block);
    if (!source.checksums.empty()) {
        for (std::size_t i = 0; i < block.size(); i += sector_bytes) {
            const auto sector = (bytes.offset + i) / sector_bytes;
            if (crc32(block.subspan(i, sector_bytes)) != source.checksums[sector]) {
                throw std::runtime_error("tensor sector checksum mismatch");
            }
        }
    }
    const auto payload = layout_.payload_bytes(tensor);
    if (bytes.end() > payload) {
        const auto padding = block.subspan(static_cast<std::size_t>(payload - bytes.offset));
        if (std::any_of(padding.begin(), padding.end(), [](Byte b) { return b != 0; })) {
            throw std::runtime_error("nonzero tensor padding");
        }
    }
    return block;
}

template<class Visitor>
void TableIoReader::visit_rows(const ReadPlan& plan, Tensor tensor, Visitor visit) {
    const auto width = static_cast<std::size_t>(layout_.row_bytes(tensor));
    for (const auto& extent : plan.extents(tensor)) {
        const auto block = read_extent(tensor, extent.bytes);
        for (auto i = extent.first_row; i < extent.first_row + extent.row_count; ++i) {
            const auto& row = plan.rows()[i];
            const auto offset = tensor == Tensor::codes ? row.codes_offset : row.scales_offset;
            visit(i, row, block.subspan(static_cast<std::size_t>(offset), width));
        }
    }
}

void TableIoReader::read_raw(const ReadPlan& plan, std::span<Byte> codes,
                             std::span<Byte> scales) {
    validate(plan);
    const auto count = plan.destinations().size();
    if (codes.size() / layout_.dimension() < count ||
        scales.size() / layout_.row_bytes(Tensor::scales) < count) {
        throw std::length_error("insufficient raw output");
    }
    for (auto tensor : {Tensor::codes, Tensor::scales}) {
        auto output = tensor == Tensor::codes ? codes : scales;
        visit_rows(plan, tensor, [&](std::size_t, const ScatterRow& row, auto data) {
            for (auto index : destinations(plan, row)) {
                std::memcpy(output.data() + index * data.size(), data.data(), data.size());
            }
        });
    }
}

void TableIoReader::read_decoded(const ReadPlan& plan, std::span<float> output) {
    validate(plan);
    if (output.size() / layout_.dimension() < plan.destinations().size()) {
        throw std::length_error("insufficient FP32 output");
    }
    // Stage just the scales so the code and scale extents can partition the
    // unique rows differently. Decode each unique row into its first slot.
    visit_rows(plan, Tensor::scales, [&](std::size_t i, const ScatterRow&, auto data) {
        std::memcpy(staged_scales_.data() + i * data.size(), data.data(), data.size());
    });
    const auto width = static_cast<std::size_t>(layout_.row_bytes(Tensor::scales));
    visit_rows(plan, Tensor::codes, [&](std::size_t i, const ScatterRow& row, auto data) {
        const auto slots = destinations(plan, row);
        const auto decoded = output.subspan(slots.front() * data.size(), data.size());
        decode_row(data, std::span(staged_scales_).subspan(i * width, width), decoded);
        for (auto index : slots.subspan(1)) {
            std::memcpy(output.data() + index * data.size(), decoded.data(), decoded.size_bytes());
        }
    });
}

} // namespace ngram
