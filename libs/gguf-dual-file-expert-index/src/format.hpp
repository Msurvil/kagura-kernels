// SPDX-License-Identifier: MIT
#pragma once

#include "gguf_dual/index.hpp"

#include <algorithm>
#include <limits>
#include <string_view>

namespace gguf_dual::format {

using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Text = std::string_view;
inline constexpr auto max64 = (std::numeric_limits<U64>::max)();

// The parser unwinds only to build(). Diagnostics contain no owned strings.
struct Context : TopologyError {
    [[noreturn]] void fail(ErrorCode kind, Text reason, U64 want = 0, U64 got = 0) const {
        TopologyError error = *this;
        error.code = kind;
        error.detail = reason;
        error.expected = want;
        error.actual = got;
        throw error;
    }

    U64 add(U64 a, U64 b) const {
        if (a > max64 - b)
            fail(ErrorCode::Overflow, "sum exceeds 64 bits", max64 - b, a);
        return a + b;
    }

    U64 mul(U64 a, U64 b) const {
        if (b && a > max64 / b)
            fail(ErrorCode::Overflow, "product exceeds 64 bits", max64 / b, a);
        return a * b;
    }
};

struct Encoding {
    U32 elements, bytes;
    bool weight = true;
};

// GGML storage blocks, including scale and auxiliary data. Retired type
// numbers have no portable on-disk representation and are rejected.
inline Encoding encoding(U32 type, const Context& ctx) {
    switch (type) {
    case 0: return {1, 4};       // F32
    case 1: return {1, 2};       // F16
    case 2: return {32, 18};     // Q4_0
    case 3: return {32, 20};     // Q4_1
    case 6: return {32, 22};     // Q5_0
    case 7: return {32, 24};     // Q5_1
    case 8: return {32, 34};     // Q8_0
    case 9: return {32, 36};     // Q8_1
    case 10: return {256, 84};   // Q2_K
    case 11: return {256, 110};  // Q3_K
    case 12: return {256, 144};  // Q4_K
    case 13: return {256, 176};  // Q5_K
    case 14: return {256, 210};  // Q6_K
    case 15: return {256, 292};  // Q8_K
    case 16: return {256, 66};   // IQ2_XXS
    case 17: return {256, 74};   // IQ2_XS
    case 18: return {256, 98};   // IQ3_XXS
    case 19: return {256, 50};   // IQ1_S
    case 20: return {32, 18};    // IQ4_NL
    case 21: return {256, 110};  // IQ3_S
    case 22: return {256, 82};   // IQ2_S
    case 23: return {256, 136};  // IQ4_XS
    case 24: return {1, 1, false}; // I8
    case 25: return {1, 2, false}; // I16
    case 26: return {1, 4, false}; // I32
    case 27: return {1, 8, false}; // I64
    case 28: return {1, 8};      // F64
    case 29: return {256, 56};   // IQ1_M
    case 30: return {1, 2};      // BF16
    case 34: return {256, 54};   // TQ1_0
    case 35: return {256, 66};   // TQ2_0
    case 39: return {32, 17};    // MXFP4
    case 40: return {64, 36};    // NVFP4
    default: ctx.fail(ErrorCode::TensorType, "unsupported GGML type", 0, type);
    }
}

enum class Kind : U32 {
    U8, I8, U16, I16, UInt32, I32, F32, Bool, String, Array, UInt64, I64, F64
};

struct Metadata {
    Text key, text;
    Kind kind;
    U64 value, offset;
};

class Reader {
public:
    Reader(Bytes file, Context& context) : bytes_(file), ctx_(context) {}

    U64 position() const { return pos_; }
    U64 remaining() const { return bytes_.size() - pos_; }

    void header() {
        auto magic = number(4);
        if (magic != 0x46554747 && magic != 0x47475546)
            ctx_.fail(ErrorCode::Magic, "invalid GGUF magic", 0x46554747, magic);
        const auto version = number(4);
        big_ = version == 0x03000000;
        if ((!big_ && version != 3) || (!big_ && magic == 0x47475546))
            ctx_.fail(ErrorCode::Version, "expected GGUF v3", 3, version);
    }

    U64 number(unsigned width) {
        const auto field = take(width);
        U64 value = 0;
        for (unsigned i = 0; i < width; ++i) {
            const auto byte = field[big_ ? i : width - i - 1];
            value = (value << 8) | std::to_integer<unsigned>(byte);
        }
        return value;
    }

    U32 u32() { return static_cast<U32>(number(4)); }
    U64 u64() { return number(8); }

    Text string() {
        const auto field = take(u64());
        return {reinterpret_cast<const char*>(field.data()), field.size()};
    }

    Metadata metadata() {
        const auto offset = position();
        const auto key = string();
        if (key.empty() || key.size() > 65535 || key.find('\0') != Text::npos)
            ctx_.fail(ErrorCode::Metadata, "invalid metadata key");
        const auto kind = read_kind();
        Metadata field{key, {}, kind, 0, offset};
        if (kind == Kind::String)
            field.text = string();
        else if (kind == Kind::Array)
            array(0);
        else {
            field.value = number(width(kind));
            if (kind == Kind::Bool && field.value > 1)
                ctx_.fail(ErrorCode::Metadata, "invalid boolean", 1, field.value);
        }
        return field;
    }

private:
    Bytes take(U64 size) {
        ctx_.file_offset = pos_;
        if (size > remaining())
            ctx_.fail(ErrorCode::Truncated, "field extends past EOF", size, remaining());
        const auto result = bytes_.subspan(pos_, static_cast<std::size_t>(size));
        pos_ += result.size();
        return result;
    }

    Kind read_kind() {
        const auto tag = u32();
        if (tag > static_cast<U32>(Kind::F64))
            ctx_.fail(ErrorCode::Metadata, "unknown metadata type", 12, tag);
        return static_cast<Kind>(tag);
    }

    static unsigned width(Kind kind) {
        constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        return widths[static_cast<U32>(kind)];
    }

    void array(unsigned depth) {
        if (depth == 64)
            ctx_.fail(ErrorCode::Metadata, "array nesting exceeds 64 levels");
        const auto kind = read_kind();
        const auto count = u64();
        if (kind == Kind::Array || kind == Kind::String) {
            if (count > remaining() / (kind == Kind::String ? 8 : 12))
                ctx_.fail(ErrorCode::Truncated, "array count exceeds remaining file");
            for (U64 i = 0; i < count; ++i) {
                if (kind == Kind::Array)
                    array(depth + 1);
                else
                    string();
            }
        } else {
            const auto data = take(ctx_.mul(count, width(kind)));
            if (kind == Kind::Bool &&
                std::any_of(data.begin(), data.end(), [](std::byte b) { return b > std::byte{1}; }))
                ctx_.fail(ErrorCode::Metadata, "invalid boolean array");
        }
    }

    Bytes bytes_;
    Context& ctx_;
    std::size_t pos_ = 0;
    bool big_ = false;
};

} // namespace gguf_dual::format
