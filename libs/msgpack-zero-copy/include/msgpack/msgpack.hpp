// SPDX-License-Identifier: MIT
#ifndef MSGPACK_ZERO_COPY_MSGPACK_HPP
#define MSGPACK_ZERO_COPY_MSGPACK_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace msgpack {

using Bytes = std::span<const std::byte>;

struct Extension {
    std::int8_t type{};
    Bytes data;
};

enum class ErrorCode {
    Ok,
    UnexpectedEnd,
    InvalidTag,
    TypeMismatch,
    IntegerOutOfRange,
    DepthLimitExceeded,
    LengthOverflow,
    BufferTooSmall
};

enum class Type : std::uint8_t {
    Nil, Bool, UInt, Int, Float32, Float64, String, Binary, Array, Map, Ext, Invalid
};

namespace detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

// Width is the number of big-endian bytes following the tag. For variable
// length objects it describes the length field, not the payload.
struct Format {
    Type type;
    std::uint8_t width = 0;
    std::uint8_t immediate = 0;
};

constexpr Format format(std::uint8_t tag) noexcept {
    if (tag <= 0x7f) return {Type::UInt, 0, tag};
    if (tag <= 0x8f) return {Type::Map, 0, static_cast<std::uint8_t>(tag & 15)};
    if (tag <= 0x9f) return {Type::Array, 0, static_cast<std::uint8_t>(tag & 15)};
    if (tag <= 0xbf) return {Type::String, 0, static_cast<std::uint8_t>(tag & 31)};
    if (tag >= 0xe0) return {Type::Int, 0, tag};
    switch (tag) {
    case 0xc0: return {Type::Nil};
    case 0xc2: return {Type::Bool};
    case 0xc3: return {Type::Bool, 0, 1};
    case 0xc4: return {Type::Binary, 1};
    case 0xc5: return {Type::Binary, 2};
    case 0xc6: return {Type::Binary, 4};
    case 0xc7: return {Type::Ext, 1};
    case 0xc8: return {Type::Ext, 2};
    case 0xc9: return {Type::Ext, 4};
    case 0xca: return {Type::Float32, 4};
    case 0xcb: return {Type::Float64, 8};
    case 0xcc: return {Type::UInt, 1};
    case 0xcd: return {Type::UInt, 2};
    case 0xce: return {Type::UInt, 4};
    case 0xcf: return {Type::UInt, 8};
    case 0xd0: return {Type::Int, 1};
    case 0xd1: return {Type::Int, 2};
    case 0xd2: return {Type::Int, 4};
    case 0xd3: return {Type::Int, 8};
    case 0xd4: return {Type::Ext, 0, 1};
    case 0xd5: return {Type::Ext, 0, 2};
    case 0xd6: return {Type::Ext, 0, 4};
    case 0xd7: return {Type::Ext, 0, 8};
    case 0xd8: return {Type::Ext, 0, 16};
    case 0xd9: return {Type::String, 1};
    case 0xda: return {Type::String, 2};
    case 0xdb: return {Type::String, 4};
    case 0xdc: return {Type::Array, 2};
    case 0xdd: return {Type::Array, 4};
    case 0xde: return {Type::Map, 2};
    case 0xdf: return {Type::Map, 4};
    default:   return {Type::Invalid}; // 0xc1 is reserved.
    }
}

inline constexpr auto formats = [] {
    std::array<Format, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = format(static_cast<std::uint8_t>(i));
    return table;
}();

inline std::uint64_t load_be(const std::byte* p, unsigned width) noexcept {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
        value = (value << 8) | std::to_integer<std::uint8_t>(p[i]);
    return value;
}

inline void store_be(std::byte* p, std::uint64_t value, unsigned width) noexcept {
    while (width != 0) {
        p[--width] = static_cast<std::byte>(value & 0xff);
        value >>= 8;
    }
}

} // namespace detail

// Views borrow the input. Every operation either consumes its entire result
// (one header for a container) or leaves the reader and output unchanged.
class MsgPackReader {
public:
    static constexpr std::size_t max_depth = 64;

    explicit MsgPackReader(Bytes input, std::size_t limit = max_depth) noexcept
        : input_(input), limit_(limit < max_depth ? limit : max_depth) {}

    [[nodiscard]] std::size_t position() const noexcept { return state_.pos; }
    [[nodiscard]] std::size_t remaining() const noexcept { return input_.size() - position(); }
    [[nodiscard]] std::size_t depth() const noexcept { return state_.depth; }
    [[nodiscard]] bool at_end() const noexcept { return remaining() == 0; }

    [[nodiscard]] ErrorCode peek_type(Type& out) const noexcept {
        if (at_end()) return ErrorCode::UnexpectedEnd;
        const Type type = detail::formats[std::to_integer<unsigned>(input_[position()])].type;
        if (type == Type::Invalid) return ErrorCode::InvalidTag;
        out = type;
        return ErrorCode::Ok;
    }

    [[nodiscard]] ErrorCode read_nil() noexcept {
        Token token;
        return read<Type::Nil>(token);
    }

    [[nodiscard]] ErrorCode read_bool(bool& out) noexcept {
        Token token;
        const auto error = read<Type::Bool>(token);
        if (error == ErrorCode::Ok) out = token.value != 0;
        return error;
    }

    [[nodiscard]] ErrorCode read_uint(std::uint64_t& out) noexcept {
        Token token;
        const auto error = read<Type::UInt>(token);
        if (error == ErrorCode::Ok) out = token.value;
        return error;
    }

    [[nodiscard]] ErrorCode read_int(std::int64_t& out) noexcept {
        Token token;
        const auto error = read<Type::Int>(token);
        if (error == ErrorCode::Ok) out = static_cast<std::int64_t>(token.value);
        return error;
    }

    [[nodiscard]] ErrorCode read_float(float& out) noexcept {
        Token token;
        const auto error = read<Type::Float32>(token);
        if (error == ErrorCode::Ok)
            out = std::bit_cast<float>(static_cast<std::uint32_t>(token.value));
        return error;
    }

    [[nodiscard]] ErrorCode read_double(double& out) noexcept {
        Token token;
        const auto error = read<Type::Float64>(token);
        if (error == ErrorCode::Ok) out = std::bit_cast<double>(token.value);
        return error;
    }

    [[nodiscard]] ErrorCode read_string(std::string_view& out) noexcept {
        Token token;
        const auto error = read<Type::String>(token);
        if (error == ErrorCode::Ok)
            out = {reinterpret_cast<const char*>(token.data.data()), token.data.size()};
        return error;
    }

    [[nodiscard]] ErrorCode read_bin(Bytes& out) noexcept {
        Token token;
        const auto error = read<Type::Binary>(token);
        if (error == ErrorCode::Ok) out = token.data;
        return error;
    }

    [[nodiscard]] ErrorCode read_ext(Extension& out) noexcept {
        Token token;
        const auto error = read<Type::Ext>(token);
        if (error == ErrorCode::Ok) out = {token.ext_type, token.data};
        return error;
    }

    [[nodiscard]] ErrorCode read_array_header(std::uint32_t& out) noexcept {
        Token token;
        const auto error = read<Type::Array>(token);
        if (error == ErrorCode::Ok) out = static_cast<std::uint32_t>(token.value);
        return error;
    }

    [[nodiscard]] ErrorCode read_map_header(std::uint32_t& out) noexcept {
        Token token;
        const auto error = read<Type::Map>(token);
        if (error == ErrorCode::Ok) out = static_cast<std::uint32_t>(token.value);
        return error;
    }

    [[nodiscard]] ErrorCode skip_value() noexcept {
        State next = state_;
        // The walk writes only unused stack slots until this subtree closes.
        // A failure can discard the local cursor even after many children.
        do {
            Token token;
            const auto error = parse(next, token);
            if (error != ErrorCode::Ok) return error;
        } while (next.depth > state_.depth);
        state_ = next;
        return ErrorCode::Ok;
    }

private:
    struct Token {
        Type type;
        std::uint64_t value;
        Bytes data;
        std::int8_t ext_type{};
    };

    struct State {
        std::size_t pos = 0;
        std::size_t pending = 0; // Total outstanding values at all open levels.
        std::size_t depth = 0;
    };

    template<Type expected>
    ErrorCode read(Token& token) noexcept {
        State next = state_;
        const auto error = parse(next, token);
        if (error != ErrorCode::Ok) return error;
        if (token.type != expected) {
            if constexpr (expected == Type::UInt || expected == Type::Int) {
                if (token.type != Type::Int && token.type != Type::UInt)
                    return ErrorCode::TypeMismatch;
                // A set high bit means either negative Int or UInt above INT64_MAX.
                if ((token.value >> 63) != 0) return ErrorCode::IntegerOutOfRange;
            } else {
                return ErrorCode::TypeMismatch;
            }
        }
        state_ = next;
        return ErrorCode::Ok;
    }

    ErrorCode parse(State& next, Token& token) noexcept {
        if (next.pos == input_.size()) return ErrorCode::UnexpectedEnd;

        // Reserve at least a tag byte for every sibling, including outer levels.
        // This invariant bounds both the cursor and the sum of pending children.
        const std::size_t siblings = next.pending == 0 ? 0 : next.pending - 1;
        const std::size_t end = input_.size() - siblings;
        const auto tag = std::to_integer<unsigned>(input_[next.pos++]);
        const auto fmt = detail::formats[tag];
        token.type = fmt.type;
        if (fmt.type == Type::Invalid) return ErrorCode::InvalidTag;
        if (fmt.width > end - next.pos) return ErrorCode::UnexpectedEnd;

        token.value = fmt.immediate;
        if (fmt.width != 0) {
            token.value = detail::load_be(input_.data() + next.pos, fmt.width);
            next.pos += fmt.width;
        }
        next.pending = siblings;
        switch (fmt.type) {
        case Type::Int: {
            // Sign extend the two's complement field; a negative fixint is
            // already an 8-bit signed value in its tag.
            const unsigned bits = fmt.width == 0 ? 8u : 8u * fmt.width;
            const auto sign = std::uint64_t{1} << (bits - 1);
            token.value = (token.value ^ sign) - sign;
            break;
        }
        case Type::Ext:
            if (next.pos == end) return ErrorCode::UnexpectedEnd;
            token.ext_type = std::to_integer<std::int8_t>(input_[next.pos++]);
            [[fallthrough]];
        case Type::String:
        case Type::Binary:
            if (token.value > end - next.pos) return ErrorCode::UnexpectedEnd;
            token.data = input_.subspan(next.pos, static_cast<std::size_t>(token.value));
            next.pos += token.data.size();
            break;
        case Type::Array:
        case Type::Map: {
            if (next.depth == limit_) return ErrorCode::DepthLimitExceeded;
            const std::uint64_t children = token.value * (fmt.type == Type::Map ? 2u : 1u);
            if (children > end - next.pos) return ErrorCode::UnexpectedEnd;
            if (children != 0) {
                // Save the outstanding count at which this level finishes.
                bases_[next.depth++] = siblings;
                next.pending += static_cast<std::size_t>(children);
                return ErrorCode::Ok;
            }
            break;
        }
        default:
            break;
        }
        while (next.depth != 0 && next.pending == bases_[next.depth - 1])
            --next.depth;
        return ErrorCode::Ok;
    }

    Bytes input_;
    std::size_t limit_;
    State state_;
    std::array<std::size_t, max_depth> bases_{};
};

// A fixed span starts at offset zero. A vector is appended to, and must
// remain under the writer's control while it is in use.
class MsgPackWriter {
public:
    explicit MsgPackWriter(std::span<std::byte> out) noexcept : fixed_(out) {}
    explicit MsgPackWriter(std::vector<std::byte>& out) noexcept
        : vector_(&out), start_(out.size()) {}

    [[nodiscard]] std::size_t size() const noexcept {
        return vector_ ? vector_->size() - start_ : used_;
    }

    [[nodiscard]] Bytes written() const noexcept {
        return vector_ ? Bytes(*vector_).subspan(start_) : fixed_.first(used_);
    }

    [[nodiscard]] ErrorCode write_nil() { return emit(0xc0); }
    [[nodiscard]] ErrorCode write_bool(bool value) { return emit(value ? 0xc3 : 0xc2); }

    [[nodiscard]] ErrorCode write_uint(std::uint64_t value) {
        if (value <= 0x7f) return emit(static_cast<std::uint8_t>(value));
        if (value <= UINT8_MAX) return emit(0xcc, 1, value);
        if (value <= UINT16_MAX) return emit(0xcd, 2, value);
        if (value <= UINT32_MAX) return emit(0xce, 4, value);
        return emit(0xcf, 8, value);
    }

    [[nodiscard]] ErrorCode write_int(std::int64_t value) {
        if (value >= 0) return write_uint(static_cast<std::uint64_t>(value));
        if (value >= -32) return emit(static_cast<std::uint8_t>(value));
        const auto bits = static_cast<std::uint64_t>(value);
        if (value >= INT8_MIN) return emit(0xd0, 1, bits);
        if (value >= INT16_MIN) return emit(0xd1, 2, bits);
        if (value >= INT32_MIN) return emit(0xd2, 4, bits);
        return emit(0xd3, 8, bits);
    }

    [[nodiscard]] ErrorCode write_float(float value) {
        return emit(0xca, 4, std::bit_cast<std::uint32_t>(value));
    }

    [[nodiscard]] ErrorCode write_double(double value) {
        return emit(0xcb, 8, std::bit_cast<std::uint64_t>(value));
    }

    [[nodiscard]] ErrorCode write_string(std::string_view value) {
        const auto bytes = std::as_bytes(std::span(value.data(), value.size()));
        if (bytes.size() < 32)
            return emit(static_cast<std::uint8_t>(0xa0 | bytes.size()), 0, 0, bytes);
        return variable(0xd9, bytes);
    }

    [[nodiscard]] ErrorCode write_bin(Bytes data) { return variable(0xc4, data); }

    [[nodiscard]] ErrorCode write_ext(std::int8_t type, Bytes data) {
        switch (data.size()) {
        case 1:  return emit(0xd4, 0, 0, data, true, type);
        case 2:  return emit(0xd5, 0, 0, data, true, type);
        case 4:  return emit(0xd6, 0, 0, data, true, type);
        case 8:  return emit(0xd7, 0, 0, data, true, type);
        case 16: return emit(0xd8, 0, 0, data, true, type);
        default: return variable(0xc7, data, true, type);
        }
    }

    [[nodiscard]] ErrorCode write_array_header(std::uint64_t count) {
        return container(0x90, 0xdc, count);
    }

    [[nodiscard]] ErrorCode write_map_header(std::uint64_t pairs) {
        return container(0x80, 0xde, pairs);
    }

private:
    ErrorCode container(std::uint8_t fixed, std::uint8_t tag16, std::uint64_t count) {
        if (count < 16) return emit(static_cast<std::uint8_t>(fixed | count));
        if (count <= UINT16_MAX) return emit(tag16, 2, count);
        if (count <= UINT32_MAX) return emit(static_cast<std::uint8_t>(tag16 + 1), 4, count);
        return ErrorCode::LengthOverflow;
    }

    ErrorCode variable(std::uint8_t tag8, Bytes data, bool ext = false, std::int8_t type = 0) {
        const auto n = data.size();
        if (n > UINT32_MAX) return ErrorCode::LengthOverflow;
        if (n <= UINT8_MAX) return emit(tag8, 1, n, data, ext, type);
        if (n <= UINT16_MAX) return emit(static_cast<std::uint8_t>(tag8 + 1), 2, n, data, ext, type);
        return emit(static_cast<std::uint8_t>(tag8 + 2), 4, n, data, ext, type);
    }

    ErrorCode emit(std::uint8_t tag, unsigned width = 0, std::uint64_t value = 0,
                   Bytes data = {}, bool ext = false, std::int8_t type = 0) {
        const std::size_t header = 1u + width + (ext ? 1u : 0u);
        const std::size_t room = vector_ ? vector_->max_size() - vector_->size()
                                         : fixed_.size() - used_;
        if (header > room || data.size() > room - header)
            return vector_ ? ErrorCode::LengthOverflow : ErrorCode::BufferTooSmall;

        const auto total = header + data.size();
        std::byte* dest;
        if (vector_) {
            const auto old = vector_->size();
            // A view of bytes already written can be the next payload. Save
            // its offset if resize would invalidate the source pointer.
            std::size_t source = old;
            if (!data.empty() && old != 0 && old + total > vector_->capacity()) {
                const auto* begin = vector_->data();
                const std::less<const std::byte*> less;
                if (!less(data.data(), begin) && less(data.data(), begin + old))
                    source = static_cast<std::size_t>(data.data() - begin);
            }
            vector_->resize(old + total);
            if (source != old) data = Bytes(*vector_).subspan(source, data.size());
            dest = vector_->data() + old;
        } else {
            dest = fixed_.data() + used_;
            used_ += total;
        }

        // Move first so even a source overlapping the new header is safe.
        if (!data.empty()) std::memmove(dest + header, data.data(), data.size());
        dest[0] = static_cast<std::byte>(tag);
        detail::store_be(dest + 1, value, width);
        if (ext) dest[header - 1] = static_cast<std::byte>(static_cast<std::uint8_t>(type));
        return ErrorCode::Ok;
    }

    std::span<std::byte> fixed_;
    std::vector<std::byte>* vector_ = nullptr;
    std::size_t start_ = 0;
    std::size_t used_ = 0;
};

} // namespace msgpack

#endif // MSGPACK_ZERO_COPY_MSGPACK_HPP
