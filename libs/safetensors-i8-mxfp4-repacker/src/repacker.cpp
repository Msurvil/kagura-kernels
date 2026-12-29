#include <mxfp4/repacker.hpp>

#include "checked.hpp"

#include <algorithm>
#include <cstring>
#include <string_view>
#include <utility>

namespace mxfp4 {
namespace {

using detail::add;
using detail::multiply;

Entry plan_entry(const std::string& name, const Tensor& weight, const Tensor& scale,
                 std::uint64_t input_start, std::uint64_t offset, bool align_rows) {
    const bool packed = weight.dtype == "U8";
    if ((!packed && weight.dtype != "I8") || scale.dtype != "U8")
        throw std::invalid_argument("expected I8 or U8 weights and U8 scales for " + name);
    if (weight.shape.empty() || weight.shape.size() != scale.shape.size() ||
        !std::equal(weight.shape.begin(), weight.shape.end() - 1, scale.shape.begin()))
        throw std::invalid_argument("incompatible weight and scale dimensions for " + name);

    auto shape = weight.shape;
    shape.back() = multiply(shape.back(), packed ? 2 : 1);
    const auto blocks = shape.back() / 32;
    if (!blocks || shape.back() % 32 || scale.shape.back() != blocks)
        throw std::invalid_argument("expected one scale per full block of 32 for " + name);

    std::uint64_t rows = 1;
    for (std::size_t i = 0; i + 1 < shape.size(); ++i) rows = multiply(rows, shape[i]);
    const auto tight = multiply(blocks, sizeof(Block));
    const auto stride = align_rows ? add(tight, 63) & ~std::uint64_t{63} : tight;
    return {name, std::move(shape), packed, add(input_start, weight.begin),
            add(input_start, scale.begin), rows, blocks, stride, offset};
}

void append_name(std::string& text, std::string_view name) {
    constexpr char hex[] = "0123456789abcdef";
    text += '"';
    for (char byte : name) {
        const auto c = static_cast<unsigned char>(byte);
        if (c < 32) {
            text += "\\u00";
            text += hex[c >> 4];
            text += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') text += '\\';
            text += static_cast<char>(c);
        }
    }
    text += '"';
}

std::string make_manifest(std::span<const Entry> entries, bool align_rows) {
    std::string text(8, '\0');
    text += R"({"format":"MXFP4","version":1,"row_alignment":)";
    text += align_rows ? "64" : "1";
    text += R"(,"tensors":[)";
    bool first = true;
    for (const auto& entry : entries) {
        if (!first) text += ',';
        first = false;
        text += R"({"name":)";
        append_name(text, entry.name);
        text += R"(,"source_dtype":")";
        text += entry.packed_input ? "U8" : "I8";
        text += R"(","shape":[)";
        for (std::size_t i = 0; i < entry.shape.size(); ++i) {
            if (i) text += ',';
            text += std::to_string(entry.shape[i]);
        }
        text += R"(],"offset":)" + std::to_string(entry.offset);
        text += R"(,"row_stride":)" + std::to_string(entry.row_stride);
        text += '}';
    }
    text += "]}";
    if (align_rows) while (text.size() % 64) text += ' ';
    const std::uint64_t length = text.size() - 8;
    for (unsigned i = 0; i < 8; ++i)
        text[i] = static_cast<char>((length >> (8 * i)) & 255u);
    return text;
}

void check_block(const Codec& codec, const Block& block, const std::uint8_t* weights,
                 bool packed, std::uint8_t scale) {
    const auto decoded = codec.unpack(block);
    if (block.scale != scale) throw std::runtime_error("MXFP4 scale mismatch");
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const auto code = packed
            ? static_cast<std::uint8_t>((weights[i / 2] >> (4 * (i % 2))) & 15)
            : weights[i];
        if (dequantize_bits(code, scale) != dequantize_bits(decoded[i], block.scale))
            throw std::runtime_error("MXFP4 dequantization mismatch");
        // Distinct codes can both overflow, or both decode as NaN.
        if (code != decoded[i]) throw std::runtime_error("MXFP4 nibble mismatch");
    }
}

} // namespace

Mxfp4Repacker::Mxfp4Repacker(Reader& source, Options options)
    : source_(source), codec_(options.backend) {
    const auto header = parse_header(source_, options.limits);
    std::size_t scales = 0;
    for (const auto& [name, weight] : header.tensors) {
        if (name.ends_with(".weight_scale")) ++scales;
        if (!name.ends_with(".weight")) continue;
        const auto it = header.tensors.find(name + "_scale");
        if (it == header.tensors.end()) throw std::invalid_argument("missing scale for " + name);
        auto entry = plan_entry(name, weight, it->second, header.data_start, size_, options.align_rows);
        size_ = add(size_, multiply(entry.rows, entry.row_stride));
        entries_.push_back(std::move(entry));
    }
    if (entries_.size() != scales) throw std::invalid_argument("orphan weight_scale tensor");
    if (entries_.empty()) throw std::invalid_argument("no MXFP4 tensor pairs");
    if (options.manifest) manifest_ = make_manifest(entries_, options.align_rows);
    size_ = add(size_, data_start());
}

void Mxfp4Repacker::repack(Writer& destination) const {
    transfer(&destination, nullptr);
}

void Mxfp4Repacker::verify(Reader& output) const {
    if (output.size() != size_) throw std::runtime_error("MXFP4 output length mismatch");
    transfer(nullptr, &output);
}

void Mxfp4Repacker::transfer(Writer* destination, Reader* output) const {
    constexpr std::size_t batch = 1024;
    std::array<std::uint8_t, batch * 32> weights;
    std::array<std::uint8_t, batch> scales;
    std::array<Block, batch> records;
    std::uint64_t position = 0;

    // Both the manifest and the row padding have known, deterministic bytes.
    const auto literal = [&](Bytes expected) {
        while (!expected.empty()) {
            const auto part = expected.first(std::min(expected.size(), weights.size()));
            if (destination) {
                destination->write(part);
            } else {
                output->read(position, {weights.data(), part.size()});
                if (std::memcmp(part.data(), weights.data(), part.size()) != 0)
                    throw std::runtime_error("MXFP4 manifest or padding mismatch");
            }
            position += part.size();
            expected = expected.subspan(part.size());
        }
    };
    literal({reinterpret_cast<const std::uint8_t*>(manifest_.data()), manifest_.size()});

    constexpr std::array<std::uint8_t, 64> zeros{};
    for (const auto& entry : entries_) {
        const std::size_t width = entry.packed_input ? 16 : 32;
        const auto padding = entry.row_stride - entry.blocks_per_row * sizeof(Block);
        const auto total = entry.rows * entry.blocks_per_row;
        std::uint64_t current = 0;
        while (current < total) {
            // Without padding, batches can cross any number of row boundaries.
            const auto remaining = padding ? entry.blocks_per_row - current % entry.blocks_per_row
                                           : total - current;
            const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(batch, remaining));
            source_.read(entry.weight_offset + current * width, {weights.data(), count * width});
            source_.read(entry.scale_offset + current, {scales.data(), count});
            MutableBytes bytes{reinterpret_cast<std::uint8_t*>(records.data()), count * sizeof(Block)};
            if (output) output->read(position, bytes);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* input = weights.data() + i * width;
                if (output) {
                    check_block(codec_, records[i], input, entry.packed_input, scales[i]);
                } else if (entry.packed_input) {
                    records[i].scale = scales[i];
                    std::memcpy(records[i].packed.data(), input, 16);
                } else {
                    records[i] = codec_.pack(std::span<const std::uint8_t, 32>(input, 32), scales[i]);
                }
            }
            if (destination) destination->write(bytes);
            position += bytes.size();
            current += count;
            if (padding && count == remaining)
                literal(Bytes(zeros).first(static_cast<std::size_t>(padding)));
        }
    }
}

} // namespace mxfp4
