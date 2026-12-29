#include "detail.hpp"

#include <algorithm>
#include <bit>

namespace ggdiff::detail {
namespace {

std::string read_string(Header& h) {
    const u64 length = h.uint64();
    if (length > max_name || length > h.remaining()) invalid("invalid GGUF name length");
    std::string value(static_cast<std::size_t>(length), '\0');
    h.read(value.data(), length);
    validate_utf8(value);
    return value;
}

void skip_values(Header& h, std::uint32_t type, u64 count, unsigned depth) {
    constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type > 12 || depth > 16) invalid("invalid GGUF metadata type or nesting");
    if (widths[type]) {
        h.skip(product(widths[type], count));
        return;
    }
    if (count > h.remaining() / 8) invalid("invalid GGUF metadata count");
    for (u64 i = 0; i < count; ++i) {
        if (type == 8) {
            h.skip(h.uint64());
        } else {
            const auto kind = h.uint32();
            const auto length = h.uint64();
            skip_values(h, kind, length, depth + 1);
        }
    }
}

} // namespace

u64 parse_gguf(Header& h, std::vector<Tensor>& tensors) {
    if (h.uint32() != 0x46554747 || h.uint32() != 3) invalid("expected GGUF v3");
    const auto count = h.uint64();
    const auto pairs = h.uint64();
    if (count > max_tensors || count > h.remaining() / 32 || pairs > h.remaining() / 13)
        invalid("invalid GGUF entry count");

    std::uint32_t alignment = 32;
    bool has_alignment = false;
    for (u64 i = 0; i < pairs; ++i) {
        const auto key = read_string(h);
        const auto kind = h.uint32();
        if (key == "general.alignment") {
            if (kind != 4 || has_alignment) invalid("invalid general.alignment");
            has_alignment = true;
            alignment = h.uint32();
            if (!std::has_single_bit(alignment)) invalid("invalid GGUF alignment");
        } else {
            skip_values(h, kind, 1, 0);
        }
    }
    for (u64 i = 0; i < count; ++i) {
        Tensor t;
        t.name = read_string(h);
        const auto dims = h.uint32();
        if (!dims || dims > 4) invalid("invalid GGUF rank");
        t.shape.resize(dims);
        for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) {
            *it = h.uint64();
            if (!*it) invalid("empty GGUF dimension");
        }
        t.dtype = gguf_layout(h.uint32()).name;
        t.offset = h.uint64();
        if (t.offset % alignment) invalid("misaligned GGUF offset");
        measure(t);
        tensors.push_back(std::move(t));
    }
    return (h.pos + alignment - 1) & ~u64{alignment - 1};
}

} // namespace ggdiff::detail
