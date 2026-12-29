#include "checked.hpp"

#include <cstring>
#include <iterator>

namespace gguf {
namespace {

static_assert(sizeof(float) == 4 && sizeof(double) == 8);

void check_name(std::string_view name, std::size_t limit) {
    detail::checked_length(name.size(), limit);
    if (name.find('\0') != std::string_view::npos) throw Error("NUL in GGUF name");
}

void check_type(Type type) {
    if (type > Type::f64) throw Error("unknown metadata type");
}

struct Block {
    std::uint16_t elements;
    std::uint16_t bytes;
};

// The numeric tensor type indexes this table. Reserved and retired IDs are empty.
constexpr Block layouts[] = {
    {1,4}, {1,2}, {32,18}, {32,20}, {}, {}, {32,22}, {32,24}, {32,34}, {32,36},
    {256,84}, {256,110}, {256,144}, {256,176}, {256,210}, {256,292}, // K
    {256,66}, {256,74}, {256,98}, {256,50}, {32,18}, {256,110}, {256,82}, {256,136}, // IQ
    {1,1}, {1,2}, {1,4}, {1,8}, {1,8}, {256,56}, {1,2},
    {}, {}, {}, {256,54}, {256,66}, {}, {}, {}, {32,17}, {64,36}, {128,18}
};

} // namespace

std::uint64_t aligned(std::uint64_t offset, std::uint32_t alignment) {
    if (!alignment || alignment % 8) throw Error("alignment must be a positive multiple of 8");
    const auto remainder = offset % alignment;
    return remainder ? detail::add(offset, alignment - remainder) : offset;
}

Tensor::Tensor(std::string_view label, std::span<const std::uint64_t> shape,
               std::uint32_t type_id, std::uint64_t relative_offset)
    : type(type_id), offset(relative_offset) {
    check_name(label, max_name_bytes);
    name_size = static_cast<std::uint32_t>(label.size());
    std::copy(label.begin(), label.end(), name_bytes.begin());
    rank = static_cast<std::uint32_t>(detail::checked_length(shape.size(), dimensions.size()));
    std::copy(shape.begin(), shape.end(), dimensions.begin());
    payload_bytes();
}

std::string_view Tensor::name() const {
    return {name_bytes.data(), detail::checked_length(name_size, name_bytes.size())};
}

std::uint64_t Tensor::payload_bytes() const {
    if (!rank || rank > dimensions.size()) throw Error("invalid tensor rank");
    if (type >= std::size(layouts) || !layouts[type].elements) throw Error("unknown tensor layout");
    const auto block = layouts[type];
    if (dimensions[0] % block.elements) throw Error("incomplete quantization block");
    auto bytes = detail::multiply(dimensions[0] / block.elements, block.bytes);
    for (std::uint32_t i = 1; i < rank; ++i)
        bytes = detail::multiply(bytes, dimensions[i]);
    if (!bytes) throw Error("zero tensor dimension");
    return bytes;
}

Decoder::Decoder(const Input& input, std::endian order, std::uint64_t offset)
    : input_(input), order_(order), pos_(offset), end_(input.size()) {
    if (pos_ > end_) throw Error("decoder starts beyond input");
}

Decoder::Decoder(const Input& input, std::endian order, Region region)
    : Decoder(input, order, region.offset) {
    if (region.size > remaining()) throw Error("truncated region");
    end_ = pos_ + region.size;
}

void Decoder::skip(std::uint64_t length) {
    if (length > remaining()) throw Error("truncated GGUF value");
    pos_ += length;
}

void Decoder::bytes(std::span<std::byte> dst) {
    if (dst.size() > remaining()) throw Error("truncated GGUF field");
    while (!dst.empty()) {
        if (pos_ - cached_at_ >= cached_size_) {
            cached_at_ = pos_;
            cached_size_ = static_cast<std::size_t>(std::min<std::uint64_t>(cache_.size(), remaining()));
            input_.read_at(pos_, std::span(cache_).first(cached_size_));
        }
        const auto index = static_cast<std::size_t>(pos_ - cached_at_);
        const auto n = std::min(dst.size(), cached_size_ - index);
        std::memcpy(dst.data(), cache_.data() + index, n);
        dst = dst.subspan(n);
        pos_ += n;
    }
}

Region Decoder::string() {
    const auto length = scalar<std::uint64_t>();
    const Region region{pos_, length};
    skip(length);
    return region;
}

Type Decoder::value_type() {
    const auto type = static_cast<Type>(scalar<std::uint32_t>());
    check_type(type);
    return type;
}

Array Decoder::array() {
    return {value_type(), scalar<std::uint64_t>()};
}

void Decoder::skip_values(Type type, std::uint64_t count, unsigned depth) {
    if (type == Type::array) {
        if (depth >= max_array_depth && count) throw Error("array nesting limit exceeded");
        if (count > remaining() / 12) throw Error("truncated nested arrays");
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto a = array();
            skip_values(a.element, a.count, depth + 1);
        }
    } else if (type == Type::string) {
        if (count > remaining() / 8) throw Error("truncated strings");
        for (std::uint64_t i = 0; i < count; ++i) string();
    } else if (type == Type::boolean) {
        if (count > remaining()) throw Error("truncated booleans");
        for (std::uint64_t i = 0; i < count; ++i) scalar<bool>();
    } else {
        constexpr unsigned widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        skip(detail::multiply(count, widths[static_cast<unsigned>(type)]));
    }
}

Metadata Decoder::metadata(std::span<char> key_buffer) {
    const auto length = detail::checked_length(scalar<std::uint64_t>(),
                                               std::min(key_buffer.size(), max_key_bytes));
    bytes(std::as_writable_bytes(key_buffer.first(length)));
    const std::string_view key(key_buffer.data(), length);
    check_name(key, max_key_bytes);
    const auto type = value_type();
    const auto start = pos_;
    skip_values(type, 1, 0);
    return {key, type, {start, pos_ - start}};
}

Tensor Decoder::tensor() {
    Tensor info;
    const auto length = detail::checked_length(scalar<std::uint64_t>(), max_name_bytes);
    bytes(std::as_writable_bytes(std::span(info.name_bytes).first(length)));
    info.name_size = static_cast<std::uint32_t>(length);
    check_name(info.name(), max_name_bytes);
    info.rank = scalar<std::uint32_t>();
    if (!info.rank || info.rank > info.dimensions.size()) throw Error("invalid tensor rank");
    for (std::uint32_t i = 0; i < info.rank; ++i)
        info.dimensions[i] = scalar<std::uint64_t>();
    info.type = scalar<std::uint32_t>();
    info.offset = scalar<std::uint64_t>();
    info.payload_bytes();
    return info;
}

void Encoder::bytes(std::span<const std::byte> src) {
    const auto end = detail::add(pos_, src.size());
    if (!src.empty()) output_.write(src);
    pos_ = end;
}

void Encoder::header(std::uint64_t tensors, std::uint64_t metadata) {
    if (pos_) throw Error("header must come first");
    bytes(std::as_bytes(std::span("GGUF", 4)));
    scalar<std::uint32_t>(3);
    scalar(tensors);
    scalar(metadata);
}

void Encoder::string(std::string_view value) {
    scalar<std::uint64_t>(value.size());
    bytes(std::as_bytes(std::span(value)));
}

void Encoder::key(std::string_view name, Type type) {
    check_name(name, max_key_bytes);
    check_type(type);
    string(name);
    scalar(static_cast<std::uint32_t>(type));
}

void Encoder::array(Type element, std::uint64_t count) {
    check_type(element);
    scalar(static_cast<std::uint32_t>(element));
    scalar(count);
}

void Encoder::tensor(const Tensor& info) {
    check_name(info.name(), max_name_bytes);
    info.payload_bytes();
    string(info.name());
    scalar(info.rank);
    for (std::uint32_t i = 0; i < info.rank; ++i) scalar(info.dimensions[i]);
    scalar(info.type);
    scalar(info.offset);
}

void Encoder::pad_to(std::uint32_t alignment) {
    static constexpr std::array<std::byte, 4096> zeros{};
    const auto end = aligned(pos_, alignment);
    while (pos_ < end) {
        const auto n = std::min<std::uint64_t>(zeros.size(), end - pos_);
        bytes(std::span(zeros).first(static_cast<std::size_t>(n)));
    }
}

} // namespace gguf
